from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-trap-measured-move"


class _AtrRma:
    """Pine ``ta.atr`` Wilder/RMA smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._trs: deque[float] = deque(maxlen=period)
        self._prev_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None:
            tr = high - low
        else:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if not self.initialized:
            self._trs.append(tr)
            if len(self._trs) == self.period:
                self.value = sum(self._trs) / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + tr) / self.period

    def reset(self) -> None:
        self._trs.clear()
        self._prev_close = None
        self.value = 0.0
        self.initialized = False


class EmaTrapMeasuredMoveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_length: PositiveInt = 5
    atr_multiplier: PositiveFloat = 1.0
    ema_length: PositiveInt = 21
    target_fraction: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class EmaTrapMeasuredMove(Strategy):
    """EMA trap reversal with measured-move limit take-profit.

    FMZ index 3245 (EMA-Breakthrough-Trap-Strategy.md). Bull trap: close above prior
    rolling high, low pierces high minus ATR band, close below the EMA (``ema_length``)
    → short with TP at ``target_fraction`` of the recent high-low range. Bear trap is
    symmetric long. No Pine stop leg. Source ``period: 1d``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the
    open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The take-profit is checked on completed bars
    against the signal-close target. The added ``stop_loss_pct`` loss exit (not in the
    source) closes when a completed bar breaches the percentage from the actual average
    entry price.
    Exits latch (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending; no entry is taken on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-14: initial port.
    """

    def __init__(self, config: EmaTrapMeasuredMoveConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.lookback_length)
        self._highs: deque[float] = deque(maxlen=length + 1)
        self._lows: deque[float] = deque(maxlen=length + 1)
        self._recent_high_history: deque[float] = deque(maxlen=2)
        self._recent_low_history: deque[float] = deque(maxlen=2)
        self._atr = _AtrRma(length)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._take_profit_price: float | None = None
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        snap = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._take_profit_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._check_take_profit(high, low, is_long, is_short):
            return
        if snap is None or self._has_pending():
            return

        prev_recent_high = snap["prev_recent_high"]
        prev_recent_low = snap["prev_recent_low"]
        recent_high = snap["recent_high"]
        recent_low = snap["recent_low"]
        atr = snap["atr"]
        ema = snap["ema"]
        mult = float(self.config.atr_multiplier)

        bull_trap = (
            prev_recent_high is not None
            and close > prev_recent_high
            and low <= recent_high - atr * mult
            and close < ema
        )
        bear_trap = (
            prev_recent_low is not None
            and close < prev_recent_low
            and high >= recent_low + atr * mult
            and close > ema
        )

        move_size = recent_high - recent_low
        target_distance = move_size * float(self.config.target_fraction)

        if bull_trap and not is_short:
            self._take_profit_price = close - target_distance
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
        elif bear_trap and not is_long:
            self._take_profit_price = close + target_distance
            self._stage(OrderSide.BUY, close, opposite_open=is_short)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        del trade
        return self._update_indicators(bar)

    def _update_indicators(self, bar: Bar) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        length = int(self.config.lookback_length)
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update(high, low, close)
        self._ema.update_raw(close)
        if len(self._highs) < length or not self._atr.initialized or not self._ema.initialized:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        recent_high = max(highs[-length:])
        recent_low = min(lows[-length:])
        prev_recent_high = self._recent_high_history[-1] if self._recent_high_history else None
        prev_recent_low = self._recent_low_history[-1] if self._recent_low_history else None
        self._recent_high_history.append(recent_high)
        self._recent_low_history.append(recent_low)

        return {
            "recent_high": recent_high,
            "recent_low": recent_low,
            "prev_recent_high": prev_recent_high,
            "prev_recent_low": prev_recent_low,
            "atr": self._atr.value,
            "ema": float(self._ema.value),
        }

    def _check_take_profit(self, high: float, low: float, is_long: bool, is_short: bool) -> bool:
        if self._take_profit_price is None:
            return False
        tp = self._take_profit_price
        hit = (is_long and high >= tp) or (is_short and low <= tp)
        if hit:
            self._take_profit_price = None
            self._latch_exit(True)
            return True
        return False

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._highs.clear()
        self._lows.clear()
        self._recent_high_history.clear()
        self._recent_low_history.clear()
        self._atr.reset()
        self._ema.reset()
        self._take_profit_price = None
        self._exit_pending = False
        self._deferred_entry = None
