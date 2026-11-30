from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _PineRsi:
    """Calculate Pine v4 RSI with Wilder moving-average seeding."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []

    def update(self, close: float) -> float | None:
        """Update one close and return RSI, or None during warm-up."""
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self.previous_close = close

        if self.average_gain is None or self.average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return None
            self.average_gain = sum(self._gains) / self.period
            self.average_loss = sum(self._losses) / self.period
            self._gains.clear()
            self._losses.clear()
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        if self.average_loss == 0.0:
            self.value = 100.0
        else:
            relative_strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value

    def reset(self) -> None:
        self.previous_close = None
        self.average_gain = None
        self.average_loss = None
        self.value = None
        self._gains.clear()
        self._losses.clear()


class _SuperTrexSignal:
    """Preserve the source's carried RSI prices and recursive trend bands."""

    def __init__(
        self,
        rsi_period: int,
        oversold: float,
        overbought: float,
        supertrend_multiplier: float,
    ) -> None:
        self.rsi = _PineRsi(rsi_period)
        self.oversold = oversold
        self.overbought = overbought
        self.supertrend_multiplier = supertrend_multiplier
        self.previous_rsi: float | None = None
        # Pine's nz(previous_value) turns both carried prices into zero initially.
        self.last_open_long = 0.0
        self.last_open_short = 0.0
        self.up_trend: float | None = None
        self.down_trend: float | None = None
        self.trend = 1
        self.xy: float | None = None
        self.st_line: float | None = None

    def update(self, close: float, atr: float | None) -> tuple[bool, bool]:
        """Return the source buy and sell cross signals for one completed bar."""
        rsi = self.rsi.update(close)
        long_signal = (
            rsi is not None
            and self.previous_rsi is not None
            and rsi > self.oversold
            and self.previous_rsi <= self.oversold
        )
        short_signal = (
            rsi is not None
            and self.previous_rsi is not None
            and rsi < self.overbought
            and self.previous_rsi >= self.overbought
        )
        if rsi is not None:
            self.previous_rsi = rsi

        previous_long = self.last_open_long
        previous_short = self.last_open_short
        previous_up = self.up_trend
        previous_down = self.down_trend
        previous_xy = self.xy
        previous_line = self.st_line

        if long_signal:
            self.last_open_long = close
        if short_signal:
            self.last_open_short = close
        self.xy = self.last_open_long

        if atr is None:
            return False, False

        up_level = self.xy - self.supertrend_multiplier * atr
        down_level = self.xy + self.supertrend_multiplier * atr
        if previous_up is not None and previous_long is not None and previous_long > previous_up:
            self.up_trend = max(up_level, previous_up)
        else:
            self.up_trend = up_level
        if previous_down is not None and previous_short is not None and previous_short < previous_down:
            self.down_trend = min(down_level, previous_down)
        else:
            self.down_trend = down_level

        if previous_down is not None and close > previous_down:
            self.trend = 1
        elif previous_up is not None and close < previous_up:
            self.trend = -1
        self.st_line = self.up_trend if self.trend == 1 else self.down_trend

        buy = (
            previous_xy is not None
            and previous_line is not None
            and self.xy > self.st_line
            and previous_xy <= previous_line
        )
        sell = (
            previous_xy is not None
            and previous_line is not None
            and self.xy < self.st_line
            and previous_xy >= previous_line
        )
        return buy, sell

    def reset(self) -> None:
        self.rsi.reset()
        self.previous_rsi = None
        self.last_open_long = 0.0
        self.last_open_short = 0.0
        self.up_trend = None
        self.down_trend = None
        self.trend = 1
        self.xy = None
        self.st_line = None


STRATEGY_SLUG = "super-trex"


class SuperTrexConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    oversold: PositiveFloat = 35.0
    overbought: PositiveFloat = 70.0
    supertrend_multiplier: PositiveFloat = 4.0
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.43


class SuperTrex(Strategy):
    """Trade the source SuperTREX crossover signals on completed four-hour bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Pine ``strategy.entry`` reversals close the open position
    reduce-only first and defer the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in
    the source) closes reduce-only when a signal bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SuperTrexConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._signal = _SuperTrexSignal(
            rsi_period=config.rsi_period,
            oversold=config.oversold,
            overbought=config.overbought,
            supertrend_multiplier=config.supertrend_multiplier,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy, sell = signals
        # Pine strategy.entry reverses an existing net position on the opposite signal.
        if buy:
            side = OrderSide.BUY
        elif sell:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        signals = self._update(bar)
        if not trade or not self.atr.initialized:
            return None
        return signals

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        atr = self.atr.value if self.atr.initialized else None
        return self._signal.update(close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self._signal.reset()
