from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._avg_gain = sum(self._seed_gains) / self.period
                self._avg_loss = sum(self._seed_losses) / self.period
                if self._avg_loss == 0.0:
                    self.value = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    self.value = 100.0 - 100.0 / (1.0 + rs)
        else:
            assert self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            if self._avg_loss == 0.0:
                self.value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev_close = close


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


class _PineSmaAdx:
    """Match FMZ 5738 manual ADX using SMA-smoothed DM divided by ATR."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._plus_dm = SimpleMovingAverage(length)
        self._minus_dm = SimpleMovingAverage(length)
        self._dx = SimpleMovingAverage(length)
        self._atr = _WilderAtr(length)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self.adx = 0.0
        self._initialized = False

    @property
    def initialized(self) -> bool:
        return self._initialized

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low = high, low
            return
        up_move = high - self._prev_high
        down_move = self._prev_low - low
        plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
        minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        self._prev_high, self._prev_low = high, low
        self._plus_dm.update_raw(plus_dm)
        self._minus_dm.update_raw(minus_dm)
        self._atr.update(high, low, close)
        if not (
            self._plus_dm.initialized
            and self._minus_dm.initialized
            and self._atr.initialized
            and self._atr.value is not None
        ):
            return
        atr_val = float(self._atr.value)
        if atr_val == 0.0:
            return
        plus_di = float(self._plus_dm.value) / atr_val * 100.0
        minus_di = float(self._minus_dm.value) / atr_val * 100.0
        denom = plus_di + minus_di
        dx = 0.0 if denom == 0.0 else abs(plus_di - minus_di) / denom * 100.0
        self._dx.update_raw(dx)
        if self._dx.initialized:
            self.adx = float(self._dx.value)
            self._initialized = True


class BbRsiAdxAtrTrailBreakoutFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    adx_length: PositiveInt = 14
    rsi_length: PositiveInt = 14
    rsi_low: PositiveFloat = 40.0
    rsi_high: PositiveFloat = 60.0
    adx_threshold: PositiveFloat = 25.0
    stop_atr_mult: PositiveFloat = 1.5
    trail_atr_mult: PositiveFloat = 1.0
    trail_offset_atr_mult: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90


class BbRsiAdxAtrTrailBreakoutFlip(Strategy):
    """Bollinger breakout with RSI neutral zone, SMA-ADX filter and ATR trail.

    FMZ index 5738 (Advanced-Bollinger-Bands-Multi-Indicator-Dynamic-Trend-Breakout-Trading-Strategy.md).
    Long on close crossover above upper Bollinger band when RSI is between 40 and 60 and
    manually calculated SMA-ADX exceeds 25; short on lower-band crossunder. Initial stop
    1.5×ATR with trailing stop activating at 1×ATR and 0.5×ATR offset. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Review 2026-08-21: short trailing activates when price rises to
    ``close + trail_atr_mult × ATR`` (``high >= trail_activate``), not
    ``low <= trail_activate`` which is always true above entry.
    Managed ``order_fraction`` replaces account-balance sizing; V3 exposure checks
    protect every opening order while the initial and trailing stops remain reduce-only.
    """

    def __init__(self, config: BbRsiAdxAtrTrailBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._adx = _PineSmaAdx(int(config.adx_length))
        self._atr = _WilderAtr(int(config.adx_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._stop_price = 0.0
        self._trail_activate = 0.0
        self._trail_offset = 0.0
        self._trail_active = False
        self._extreme = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long:
            if high >= self._trail_activate:
                self._trail_active = True
            if self._trail_active:
                self._extreme = max(self._extreme, high)
                self._stop_price = max(self._stop_price, self._extreme - self._trail_offset)
            if low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trail()
                is_long = False
        elif is_short:
            if high >= self._trail_activate:
                self._trail_active = True
            if self._trail_active:
                self._extreme = min(self._extreme, low)
                self._stop_price = min(self._stop_price, self._extreme + self._trail_offset)
            if high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trail()
                is_short = False

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        atr = float(self._atr.value or 0.0)
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = close - atr * float(self.config.stop_atr_mult)
            self._trail_activate = close - atr * float(self.config.trail_atr_mult)
            self._trail_offset = atr * float(self.config.trail_offset_atr_mult)
            self._trail_active = False
            self._extreme = high
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = close + atr * float(self.config.stop_atr_mult)
            self._trail_activate = close + atr * float(self.config.trail_atr_mult)
            self._trail_offset = atr * float(self.config.trail_offset_atr_mult)
            self._trail_active = False
            self._extreme = low
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(close)
        self._rsi.update(close)
        self._adx.update(high, low, close)
        self._atr.update(high, low, close)
        ready = (
            len(self._closes) >= int(self.config.bb_length)
            and self._rsi.initialized
            and self._adx.initialized
            and self._atr.initialized
        )
        if not ready:
            self._store_band_state(close)
            return False, False
        basis = sum(self._closes) / len(self._closes)
        dev = float(self.config.bb_mult) * pstdev(self._closes)
        upper = basis + dev
        lower = basis - dev
        rsi = float(self._rsi.value or 50.0)
        rsi_ok = float(self.config.rsi_low) < rsi < float(self.config.rsi_high)
        adx_ok = self._adx.adx > float(self.config.adx_threshold)
        long_sig = short_sig = False
        if (
            trade
            and prev_close is not None
            and prev_upper is not None
            and prev_lower is not None
        ):
            long_sig = (
                _crossed_over(prev_close, prev_upper, close, upper)
                and rsi_ok
                and adx_ok
            )
            short_sig = (
                _crossed_under(prev_close, prev_lower, close, lower)
                and rsi_ok
                and adx_ok
            )
        self._store_band_state(close, upper=upper, lower=lower)
        if not trade:
            return False, False
        return long_sig, short_sig

    def _store_band_state(
        self,
        close: float,
        *,
        upper: float | None = None,
        lower: float | None = None,
    ) -> None:
        self._prev_close = close
        if upper is not None and lower is not None:
            self._prev_upper = upper
            self._prev_lower = lower

    def _clear_trail(self) -> None:
        self._stop_price = 0.0
        self._trail_activate = 0.0
        self._trail_offset = 0.0
        self._trail_active = False
        self._extreme = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size a new breakout through the shared V3 exposure contract."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-adx-atr-trail-breakout-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-adx-atr-trail-breakout-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._adx = _PineSmaAdx(int(self.config.adx_length))
        self._atr = _WilderAtr(int(self.config.adx_length))
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._clear_trail()
