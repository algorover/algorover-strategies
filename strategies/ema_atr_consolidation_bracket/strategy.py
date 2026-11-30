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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class WilderAtr:
    """Pine ``ta.atr`` with Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


STRATEGY_SLUG = "ema-atr-consolidation-bracket"


class EmaAtrConsolidationBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    ema_short: PositiveInt = 50
    ema_long: PositiveInt = 200
    consolidation_lookback: PositiveInt = 20
    consolidation_atr_ratio: PositiveFloat = 2.0
    atr_stop_mult: PositiveFloat = 2.0
    reward_risk_ratio: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaAtrConsolidationBracket(Strategy):
    """EMA trend entries with consolidation filter and ATR brackets.

    FMZ index 3426 (基于支撑位突破的动态ATR趋势跟踪策略-Dynamic-ATR-Trend-Following-Strategy-Based-on-Support-Breakout.md).
    Despite the title, executable Pine trades EMA50/EMA200 trend when the 20-bar
    range divided by ATR is not consolidating; ATR×2 stop and 1:3 reward brackets
    refresh each signal bar. Order-block helpers are display-only. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces Pine risk-percent lot sizing).
    An opposite signal closes reduce-only first and opens in ``on_position_closed`` only
    when flat with no pending orders. Because the ATR brackets re-anchor to each signal
    close, an added ``stop_loss_pct`` from the actual average entry price is the loss
    exit. After a restart a position without bracket memory gets its brackets rebuilt
    from ``avg_px_open`` and the current ATR; without ATR or a strategy position record
    it is closed. Stop/bracket exits cancel open orders and latch until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: EmaAtrConsolidationBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        lb = int(config.consolidation_lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = WilderAtr(int(config.atr_length))
        self._ema_short: float | None = None
        self._ema_long: float | None = None
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(long=is_long, high=high, low=low)
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        bullish, bearish, close, _, _ = signals
        atr_val = self._atr.value
        if atr_val is None:
            return
        if bullish:
            side, target_long = OrderSide.BUY, True
        elif bearish:
            side, target_long = OrderSide.SELL, False
        else:
            return
        stop, take_profit = self._levels(entry=close, atr=atr_val, long=target_long)
        if (target_long and is_long) or (not target_long and is_short):
            # Source refreshes the brackets from each signal close while in trend.
            self._stop_price, self._take_profit_price = stop, take_profit
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close, stop, take_profit)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, stop, take_profit)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, take_profit)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        self._enter(side, price)
        self._stop_price, self._take_profit_price = stop, take_profit

    def _levels(self, *, entry: float, atr: float, long: bool) -> tuple[float, float]:
        risk = atr * float(self.config.atr_stop_mult)
        reward = risk * float(self.config.reward_risk_ratio)
        if long:
            return entry - risk, entry + reward
        return entry + risk, entry - reward

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        atr_val = self._atr.update(high, low, close)
        self._ema_short = ema_next(self._ema_short, close, int(self.config.ema_short))
        self._ema_long = ema_next(self._ema_long, close, int(self.config.ema_long))

        lb = int(self.config.consolidation_lookback)
        if (
            atr_val is None
            or self._ema_short is None
            or self._ema_long is None
            or len(self._highs) < lb
        ):
            return None

        consolidating = (max(self._highs) - min(self._lows)) / atr_val < float(
            self.config.consolidation_atr_ratio
        )
        bullish = self._ema_short > self._ema_long and not consolidating
        bearish = self._ema_short < self._ema_long and not consolidating

        if not trade:
            return None
        return bullish, bearish, close, high, low

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _exit_hit(self, *, long: bool, high: float, low: float) -> bool:
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if long and low * 100.0 <= entry * (100.0 - pct):
            return True
        if not long and high * 100.0 >= entry * (100.0 + pct):
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart: no bracket memory; rebuild from the actual fill and current ATR.
            if self._atr.value is None:
                return True
            self._stop_price, self._take_profit_price = self._levels(
                entry=entry, atr=self._atr.value, long=long,
            )
        return self._bracket_hit(long=long, high=high, low=low)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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
        self._atr.reset()
        self._ema_short = None
        self._ema_long = None
        self._highs.clear()
        self._lows.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
