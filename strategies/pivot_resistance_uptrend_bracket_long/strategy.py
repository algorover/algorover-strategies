from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-resistance-uptrend-bracket-long"


class _SimpleMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    def update(self, close: float) -> float | None:
        self._values.append(close)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class _PivotUptrendSignals:
    """Pivot-high/low steplines matching Pine ``pivothigh`` / ``pivotlow`` on close."""

    def __init__(self, lookback_left: int, lookback_right: int) -> None:
        self.lookback_left = lookback_left
        self.lookback_right = lookback_right
        window = lookback_left + lookback_right + 1
        self._closes: deque[float] = deque(maxlen=window + lookback_right + 2)
        self.resistance: float | None = None
        self.support: float | None = None
        self.resistance_step: float | None = None
        self.support_step: float | None = None

    def update(self, close: float) -> dict[str, bool | float | None]:
        self._closes.append(close)
        pivot_high = self._pivot_high()
        pivot_low = self._pivot_low()
        if pivot_high is not None:
            self.resistance = pivot_high
            self.resistance_step = pivot_high
        if pivot_low is not None:
            self.support = pivot_low
            self.support_step = pivot_low

        resistance = self.resistance
        support = self.support
        resistance_step = self.resistance_step
        support_step = self.support_step
        price_for_long = resistance is not None and close > resistance
        price_for_short = support is not None and close < support
        inverted_close = (
            resistance_step is not None
            and support_step is not None
            and resistance_step < support_step
        )
        return {
            "long_entry": price_for_long,
            "price_for_short": price_for_short,
            "inverted_close": inverted_close,
            "resistance": resistance,
            "support": support,
        }

    def _pivot_high(self) -> float | None:
        window = self.lookback_left + self.lookback_right + 1
        if len(self._closes) < window + self.lookback_right:
            return None
        values = list(self._closes)
        center = len(values) - self.lookback_right - 1
        start = center - self.lookback_left
        segment = values[start : center + self.lookback_right + 1]
        candidate = values[center]
        if candidate == max(segment):
            return candidate
        return None

    def _pivot_low(self) -> float | None:
        window = self.lookback_left + self.lookback_right + 1
        if len(self._closes) < window + self.lookback_right:
            return None
        values = list(self._closes)
        center = len(values) - self.lookback_right - 1
        start = center - self.lookback_left
        segment = values[start : center + self.lookback_right + 1]
        candidate = values[center]
        if candidate == min(segment):
            return candidate
        return None

    def reset(self) -> None:
        self._closes.clear()
        self.resistance = None
        self.support = None
        self.resistance_step = None
        self.support_step = None


class PivotResistanceUptrendBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 20
    lookback_left: PositiveInt = 46
    lookback_right: PositiveInt = 32
    take_profit_pct: PositiveFloat = 0.02
    stop_loss_pct: PositiveFloat = 0.0175
    hard_stop_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotResistanceUptrendBracketLong(Strategy):
    """Pivot resistance breakout long with percent bracket when below resistance.

    FMZ index 5110 (Quantitative-Breakthrough-Uptrend-Reference-Strategy.md). Pine
    enters when ``close > l1V`` (last pivot-high close), closes when resistance
    stepline falls below support while profitable, and applies ``strategy.exit``
    ``strategy.exit`` stop/limit when not above resistance. Pine ``Priceforshort``
    only cancels pending entries; it does not ``strategy.close``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20: drop support-break flat close (REAL_BUG).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source bracket is armed only once a close is no longer
    above resistance and is anchored to that close, so ``hard_stop_pct`` adds an
    always-on loss exit: a completed bar whose low breaches that distance below the
    actual average entry closes (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotResistanceUptrendBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.hard_stop_pct < 100:
            raise ValueError("hard_stop_pct must be at least 0.1 and below 100")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = _SimpleMovingAverage(int(config.sma_length))
        self._pivots = _PivotUptrendSignals(
            int(config.lookback_left),
            int(config.lookback_right),
        )
        self._entry_price: float | None = None
        self._take_profit: float | None = None
        self._stop_loss: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=self.portfolio.is_net_long(trade_id),
        )
        if self._exit_pending or risk_hit:
            self._advance(bar, trade=False)
            self._clear_bracket()
            self._latch_exit(in_position)
            return
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._take_profit is not None and high >= self._take_profit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            return
        if is_long and self._stop_loss is not None and low <= self._stop_loss:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()
            return

        if is_long and signals["inverted_close"]:
            position = self.cache.positions_open(instrument_id=self.config.instrument_id)
            unrealized = 0.0
            if position:
                # Pine openprofit at the bar close (the old call passed the cache as the price).
                unrealized = position[0].unrealized_pnl(bar.close).as_double()
            if unrealized >= 0.0:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return

        if is_long and not signals["long_entry"]:
            self._refresh_bracket(close)

        if not is_long and signals["long_entry"]:
            self._enter(close)
            self._entry_price = close
            self._clear_bracket()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool | float | None]:
        close = bar.close.as_double()
        self._basis.update(close)
        signals = self._pivots.update(close)
        if not trade:
            signals = dict(signals)
            signals["long_entry"] = False
            signals["price_for_short"] = False
            signals["inverted_close"] = False
        return signals

    def _refresh_bracket(self, close: float) -> None:
        if self._entry_price is None:
            self._entry_price = close
        entry = self._entry_price
        self._stop_loss = entry * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit = entry * (1.0 + float(self.config.take_profit_pct))

    def _clear_bracket(self) -> None:
        self._entry_price = None
        self._take_profit = None
        self._stop_loss = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.hard_stop_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._basis.reset()
        self._pivots.reset()
        self._clear_bracket()
        self._exit_pending = False
