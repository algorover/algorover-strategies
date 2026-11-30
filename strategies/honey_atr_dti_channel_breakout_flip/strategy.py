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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "honey-atr-dti-channel-breakout-flip"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class _DtiFilter:
    """Pine Bobo DTI trend filter (momentum 2 / slow 20 / fast 5 / smooth 3 / signal 4)."""

    def __init__(
        self,
        *,
        momentum_period: int,
        slow_period: int,
        fast_period: int,
        smooth_period: int,
        signal_period: int,
    ) -> None:
        self._momentum_period = momentum_period
        self._slow_period = slow_period
        self._fast_period = fast_period
        self._smooth_period = smooth_period
        self._signal_period = signal_period
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._atr_rma: float | None = None
        self._udm_rma: float | None = None
        self._ddm_rma: float | None = None
        self._hlm2_ema1: float | None = None
        self._hlm2_ema2: float | None = None
        self._hlm2_ema3: float | None = None
        self._abs_ema1: float | None = None
        self._abs_ema2: float | None = None
        self._abs_ema3: float | None = None
        self._signal_ema: float | None = None
        self.signal = 0.0
        self._signal_history: deque[float] = deque(maxlen=4)
        self._ready = False

    @property
    def ready(self) -> bool:
        return self._ready

    def update(self, *, high: float, low: float, close: float) -> None:
        if self._prev_high is not None and self._prev_low is not None:
            hi_dif = high - self._prev_high
            lo_dif = self._prev_low - low
            u_dm = hi_dif if hi_dif > lo_dif and hi_dif > 0.0 else 0.0
            d_dm = lo_dif if lo_dif > hi_dif and lo_dif > 0.0 else 0.0
            true_range = max(high - low, abs(high - close), abs(low - close))
            period = self._momentum_period
            self._atr_rma = rma_next(self._atr_rma, true_range, period)
            self._udm_rma = rma_next(self._udm_rma, u_dm, period)
            self._ddm_rma = rma_next(self._ddm_rma, d_dm, period)
            if self._atr_rma and self._atr_rma > 0.0:
                di_u = 100.0 * (self._udm_rma or 0.0) / self._atr_rma
                di_d = 100.0 * (self._ddm_rma or 0.0) / self._atr_rma
                hlm2 = di_u - di_d
                abs_hlm2 = abs(hlm2)
                self._hlm2_ema1 = ema_next(self._hlm2_ema1, hlm2, self._slow_period)
                self._hlm2_ema2 = ema_next(self._hlm2_ema2, self._hlm2_ema1 or hlm2, self._fast_period)
                self._hlm2_ema3 = ema_next(self._hlm2_ema3, self._hlm2_ema2 or hlm2, self._smooth_period)
                self._abs_ema1 = ema_next(self._abs_ema1, abs_hlm2, self._slow_period)
                self._abs_ema2 = ema_next(self._abs_ema2, self._abs_ema1 or abs_hlm2, self._fast_period)
                self._abs_ema3 = ema_next(self._abs_ema3, self._abs_ema2 or abs_hlm2, self._smooth_period)
                denom = self._abs_ema3 or abs_hlm2
                if denom > 0.0 and self._hlm2_ema3 is not None:
                    dti = (100.0 * self._hlm2_ema3) / denom
                    self._signal_ema = ema_next(self._signal_ema, dti, self._signal_period)
                    if self._signal_ema is not None:
                        self.signal = self._signal_ema
                        self._signal_history.append(self.signal)
                        self._ready = len(self._signal_history) >= 4
        self._prev_high = high
        self._prev_low = low

    def signal_rising(self) -> bool:
        if len(self._signal_history) < 4:
            return False
        history = list(self._signal_history)
        return history[-1] > history[-4]

    def signal_falling(self) -> bool:
        if len(self._signal_history) < 4:
            return False
        history = list(self._signal_history)
        return history[-1] < history[-4]

    def reset(self) -> None:
        self._prev_high = None
        self._prev_low = None
        self._atr_rma = None
        self._udm_rma = None
        self._ddm_rma = None
        self._hlm2_ema1 = None
        self._hlm2_ema2 = None
        self._hlm2_ema3 = None
        self._abs_ema1 = None
        self._abs_ema2 = None
        self._abs_ema3 = None
        self._signal_ema = None
        self.signal = 0.0
        self._signal_history.clear()
        self._ready = False


class HoneyAtrDtiChannelBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    atr_lookback: PositiveInt = 13
    atr_divisor: PositiveFloat = 2.0
    momentum_period: PositiveInt = 2
    slow_period: PositiveInt = 20
    fast_period: PositiveInt = 5
    smooth_period: PositiveInt = 3
    signal_period: PositiveInt = 4
    short_atr_length: PositiveInt = 3
    long_atr_length: PositiveInt = 50
    stop_loss_ticks: PositiveInt = 100
    take_profit_ticks: int = 0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HoneyAtrDtiChannelBreakoutFlip(Strategy):
    """Daily pivot ATR channel bounce with DTI filter and middle-band exits.

    FMZ index 5366 (Honey-Trend-ATR-Breakout-Strategy.md). Executable Pine: daily
    ``pivot=(high[1]+low[1]+close[1])/3`` with prior daily ``atr(13)/atrdiv`` bands;
    hourly bounce entries with ``atr(3)>atr(50)`` and DTI signal slope; close at
    middle band; optional mintick stop (default 100 ticks, TP disabled). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` plus daily security feed.

    Strategy Refactor V3: opening orders (only when flat) go through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. The tick stop
    is checked on every completed signal bar, independent of the ATR/DTI entry gate
    (Pine ``strategy.exit`` stops are always live); the entry reference is recorded only
    for a submitted entry and is rebuilt from ``avg_px_open`` after a restart. A net
    position without a strategy position record is closed. Stop exits latch (cancel
    open orders, keep closing reduce-only) until flat with nothing pending.
    """

    def __init__(self, config: HoneyAtrDtiChannelBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 1 <= config.stop_loss_ticks <= 1_000_000:
            raise ValueError("stop_loss_ticks must be between 1 and 1000000")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._daily_atr = AverageTrueRange(int(config.atr_lookback))
        self._prev_daily_atr: float | None = None
        self._prev_daily_hlc: tuple[float, float, float] | None = None
        self._short_atr = AverageTrueRange(int(config.short_atr_length))
        self._long_atr = AverageTrueRange(int(config.long_atr_length))
        self._dti = _DtiFilter(
            momentum_period=int(config.momentum_period),
            slow_period=int(config.slow_period),
            fast_period=int(config.fast_period),
            smooth_period=int(config.smooth_period),
            signal_period=int(config.signal_period),
        )
        self._upper = 0.0
        self._lower = 0.0
        self._middle = 0.0
        self._bands_ready = False
        self._entry_price = 0.0
        self._exit_pending = False
        self._exit_pending = False

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        return (self.config.bar_type if self.config.bar_type.spec.timedelta == requested.spec.timedelta else requested), None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._on_daily_bar(data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._on_daily_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _on_daily_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._daily_atr.handle_bar(bar)
        if (
            self._daily_atr.initialized
            and self._prev_daily_atr is not None
            and self._prev_daily_hlc is not None
        ):
            prev_high, prev_low, prev_close = self._prev_daily_hlc
            pivot = (prev_high + prev_low + prev_close) / 3.0
            offset = self._prev_daily_atr / float(self.config.atr_divisor)
            self._upper = pivot + offset
            self._lower = pivot - offset
            self._middle = pivot
            self._bands_ready = True
        if self._daily_atr.initialized:
            self._prev_daily_atr = float(self._daily_atr.value)
        self._prev_daily_hlc = (high, low, close)

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._short_atr.handle_bar(bar)
        self._long_atr.handle_bar(bar)
        self._dti.update(high=high, low=low, close=close)
        if not trade:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._entry_price = 0.0
            if self._latch_exit(in_position) or stop_hit:
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if (
            not self._bands_ready
            or not self._dti.ready
            or not self._short_atr.initialized
            or not self._long_atr.initialized
        ):
            return
        if float(self._short_atr.value) <= float(self._long_atr.value):
            return

        tick = float(self.instrument.price_increment) if self.instrument else 0.0

        if is_long:
            if high > self._middle:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
                return
            if (
                self._entry_price > 0.0
                and tick > 0.0
                and int(self.config.take_profit_ticks) >= 1
            ):
                take = self._entry_price + tick * int(self.config.take_profit_ticks)
                if high >= take:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._entry_price = 0.0
                    return

        if is_short:
            if low < self._middle:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
                return
            if (
                self._entry_price > 0.0
                and tick > 0.0
                and int(self.config.take_profit_ticks) >= 1
            ):
                take = self._entry_price - tick * int(self.config.take_profit_ticks)
                if low <= take:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._entry_price = 0.0
                    return

        if is_long or is_short:
            return

        lower_touch = (
            (low <= self._lower and close > self._lower)
            or (open_ <= self._lower and close > self._lower)
        )
        upper_touch = (
            (high >= self._upper and close < self._upper)
            or (open_ >= self._upper and close < self._upper)
        )
        if lower_touch and self._dti.signal_rising():
            if self._enter(OrderSide.BUY, close):
                self._entry_price = close
        elif upper_touch and self._dti.signal_falling():
            if self._enter(OrderSide.SELL, close):
                self._entry_price = close

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source tick stop from the entry reference; rebuilt from ``avg_px_open`` if missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._entry_price <= 0.0:
            self._entry_price = float(positions[0].avg_px_open)
            if self._entry_price <= 0.0:
                return True
        tick = float(self.instrument.price_increment)
        distance = tick * int(self.config.stop_loss_ticks)
        tolerance = tick * 1e-6
        if is_long:
            return low <= self._entry_price - distance + tolerance
        return high >= self._entry_price + distance - tolerance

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.unsubscribe_bars(self.daily_bar_type)
        else:
            self.unsubscribe_bars(self.daily_composite_bar_type)

    def on_reset(self) -> None:
        self._daily_atr.reset()
        self._prev_daily_atr = None
        self._prev_daily_hlc = None
        self._short_atr.reset()
        self._long_atr.reset()
        self._dti.reset()
        self._upper = 0.0
        self._lower = 0.0
        self._middle = 0.0
        self._bands_ready = False
        self._entry_price = 0.0
        self._exit_pending = False
