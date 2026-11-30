from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pinbar-ma-pierce-trail-flip"


def _bullish_pinbar(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    lower_wick = (open_ - low) if close > open_ else (close - low)
    return lower_wick > 0.66 * span


def _bearish_pinbar(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    upper_wick = (high - close) if close > open_ else (high - open_)
    return upper_wick > 0.66 * span


def _bull_pierce(low: float, open_: float, close: float, ma: float) -> bool:
    return low < ma and open_ > ma and close > ma


def _bear_pierce(high: float, open_: float, close: float, ma: float) -> bool:
    return high > ma and open_ < ma and close < ma


class PinbarMaPierceTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_sma_period: PositiveInt = 50
    medium_ema_period: PositiveInt = 18
    fast_ema_period: PositiveInt = 6
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 0.5
    trail_atr_mult: PositiveFloat = 0.5
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PinbarMaPierceTrailFlip(Strategy):
    """Pin-bar pierce through a fan of MAs with ATR stop and ATR trail.

    FMZ index 5095 (Piercing-Pin-Bar-Reversal-Strategy.md). Requires fast EMA >
    medium EMA > slow SMA for longs (mirror for shorts), a pin bar, and a pierce
    through any of the three averages. Initial stop is prior bar extreme ± ATR×
    ``atr_stop_mult``; trail ratchets once price moves ``trail_atr_mult``×ATR in
    favor (Pine pip trail converted to ATR for crypto). Flat on fast/medium cross
    against position. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR stop/trail is the loss exit; stop and MA-cross exits
    cancel open orders and close reduce-only, latching until flat with nothing pending.
    An open position without stop state (for example after a restart) is closed through
    the same latch because the entry-bar ATR stop cannot be rebuilt from the preset.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop exit latch and restart protection.
    """

    def __init__(self, config: PinbarMaPierceTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        if config.trail_atr_mult < 0.1:
            raise ValueError("trail_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow = SimpleMovingAverage(int(config.slow_sma_period))
        self._medium = ExponentialMovingAverage(int(config.medium_ema_period))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_medium: float | None = None
        self._prev_bar: tuple[float, float, float, float, float] | None = None
        self._stop_ref_bar: tuple[float, float, float, float, float] | None = None
        self._stop_price = 0.0
        self._trail_armed = False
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        stop_hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0:
                # Open position without stop state (e.g. after a restart): exit, never hold
                # unprotected.
                stop_hit = True
            else:
                self._refresh_trail(high=high, low=low, is_long=is_long)
                stop_hit = (is_long and low <= self._stop_price) or (
                    is_short and high >= self._stop_price
                )

        long_sig, short_sig, cross_exit = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit or (cross_exit and in_position):
            self._clear_trail()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return
        if long_sig and self.config.allow_long:
            if is_long:
                return
            side = OrderSide.BUY
        elif short_sig and self.config.allow_short:
            if is_short:
                return
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float) -> None:
        if side == OrderSide.BUY:
            self._arm_long_stop()
        else:
            self._arm_short_stop()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._slow.update_raw(close)
        self._medium.update_raw(close)
        self._fast.update_raw(close)
        self._atr.update_raw(high, low, close)
        prev = self._prev_bar
        self._prev_bar = (open_, high, low, close, float(self._atr.value) if self._atr.initialized else 0.0)

        cross_exit = False
        if (
            trade
            and self._prev_fast is not None
            and self._prev_medium is not None
            and self._fast.initialized
            and self._medium.initialized
        ):
            fast = float(self._fast.value)
            medium = float(self._medium.value)
            cross_down = self._prev_fast >= self._prev_medium and fast < medium
            cross_up = self._prev_fast <= self._prev_medium and fast > medium
            if self.portfolio is not None:
                is_long = self.portfolio.is_net_long(self.config.instrument_id)
                is_short = self.portfolio.is_net_short(self.config.instrument_id)
                cross_exit = (is_long and cross_down) or (is_short and cross_up)

        if self._fast.initialized and self._medium.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_medium = float(self._medium.value)

        if (
            not trade
            or prev is None
            or not self._slow.initialized
            or not self._medium.initialized
            or not self._fast.initialized
        ):
            return False, False, cross_exit

        p_open, p_high, p_low, _p_close, p_atr = prev
        slow = float(self._slow.value)
        medium = float(self._medium.value)
        fast = float(self._fast.value)
        fan_up = fast > medium > slow
        fan_dn = fast < medium < slow
        bull_pin = _bullish_pinbar(open_, high, low, close)
        bear_pin = _bearish_pinbar(open_, high, low, close)
        bull_pierce = (
            _bull_pierce(low, open_, close, fast)
            or _bull_pierce(low, open_, close, medium)
            or _bull_pierce(low, open_, close, slow)
        )
        bear_pierce = (
            _bear_pierce(high, open_, close, fast)
            or _bear_pierce(high, open_, close, medium)
            or _bear_pierce(high, open_, close, slow)
        )
        long_sig = fan_up and bull_pin and bull_pierce
        short_sig = fan_dn and bear_pin and bear_pierce
        if long_sig or short_sig:
            self._stop_ref_bar = prev
        return long_sig, short_sig, cross_exit

    def _arm_long_stop(self) -> None:
        if self._stop_ref_bar is None:
            return
        _o, _h, prev_low, _c, atr = self._stop_ref_bar
        self._stop_price = prev_low - atr * float(self.config.atr_stop_mult)
        self._trail_armed = False

    def _arm_short_stop(self) -> None:
        if self._stop_ref_bar is None:
            return
        _o, prev_high, _l, _c, atr = self._stop_ref_bar
        self._stop_price = prev_high + atr * float(self.config.atr_stop_mult)
        self._trail_armed = False

    def _refresh_trail(self, *, high: float, low: float, is_long: bool) -> None:
        if self._prev_bar is None or not self._atr.initialized:
            return
        atr = float(self._atr.value) * float(self.config.trail_atr_mult)
        pos = self._open_position()
        if pos is None:
            return
        avg = float(pos.avg_px_open)
        if is_long:
            if high >= avg + atr:
                self._trail_armed = True
            if self._trail_armed:
                self._stop_price = max(self._stop_price, high - atr)
        else:
            if low <= avg - atr:
                self._trail_armed = True
            if self._trail_armed:
                self._stop_price = min(self._stop_price, low + atr)

    def _open_position(self):
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return positions[0] if positions else None

    def _clear_trail(self) -> None:
        self._stop_price = 0.0
        self._trail_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._slow.reset()
        self._medium.reset()
        self._fast.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_medium = None
        self._prev_bar = None
        self._stop_ref_bar = None
        self._clear_trail()
        self._exit_pending = False
        self._deferred_entry = None
