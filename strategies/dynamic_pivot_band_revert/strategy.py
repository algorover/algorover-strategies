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


STRATEGY_SLUG = "dynamic-pivot-band-revert"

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
    """Pine Bobo PAPATR DTI trend filter (momentum 2 / slow 20 / fast 5 / smooth 3 / signal 4)."""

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
            true_range = max(
                high - low,
                abs(high - close),
                abs(low - close),
            )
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


class DynamicPivotBandRevertConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_length: PositiveInt = 24
    atr_lookback: PositiveInt = 22
    atr_multiplier: PositiveFloat = 3.0
    momentum_period: PositiveInt = 2
    slow_period: PositiveInt = 20
    fast_period: PositiveInt = 5
    smooth_period: PositiveInt = 3
    signal_period: PositiveInt = 4
    short_atr_length: PositiveInt = 3
    long_atr_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 0.15
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicPivotBandRevert(Strategy):
    """Dynamic pivot ATR bands with DTI filter and middle-band mean-reversion exits.

    FMZ index 3064 (基于动态支撑阻力带的趋势跟踪策略Trend-Tracking-Strategy-Based-on-Dynamic-Pivot-Bands.md).
    Executable Pine (Bobo PAPATR): pivot from fixnan highest/lowest plus prior HLC; bands use prior
    bar ATR; bounce entries off upper/lower bands with ``atr(3) > atr(50)`` and DTI signal slope;
    close toward middle band; optional mintick stop approximated as ``stop_loss_pct``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine take-profit minticks default 0 (disabled).
    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot (``order_fraction`` replaces Pine fixed
    qty). ``stop_loss_pct`` is measured from the actual average entry price and
    checked on every completed bar (no longer only when the ATR entry filter
    passes); a breach cancels open orders and reduce-only closes through a latch
    until actually flat with nothing pending. A net position without a strategy
    position record is closed rather than held unprotected.

    Changelog:
    - 2026-09-25: Strategy Refactor V3 managed sizing, actual-fill stop and exit latch.
    - 2026-08-13: fix hpivot/lpivot ``dev``+``fixnan`` (was stuck after first std!=0 plateau).
    """

    def __init__(self, config: DynamicPivotBandRevertConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        pivot_len = int(config.pivot_length)
        self._highs: deque[float] = deque(maxlen=pivot_len)
        self._lows: deque[float] = deque(maxlen=pivot_len)
        self._h_series: deque[float] = deque()
        self._l_series: deque[float] = deque()
        self._hpivot: float | None = None
        self._lpivot: float | None = None
        self._prev_bar_hlc: tuple[float, float, float] | None = None
        self._band_atr = AverageTrueRange(int(config.atr_lookback))
        self._prev_band_atr: float | None = None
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                self._advance(bar, trade=True)
                return
        if self._has_pending():
            return

        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._advance(bar, trade=True)

        if not self._bands_ready or not self._dti.ready:
            return
        if not self._short_atr.initialized or not self._long_atr.initialized:
            return
        if float(self._short_atr.value) <= float(self._long_atr.value):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and high > self._middle:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_short and low < self._middle:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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
            self._enter(OrderSide.BUY, close)
        elif upper_touch and self._dti.signal_falling():
            self._enter(OrderSide.SELL, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        pivot_len = int(self.config.pivot_length)

        if len(self._highs) == pivot_len:
            hh = max(self._highs)
            self._h_series.append(hh)
            if len(self._h_series) > pivot_len:
                if hh == self._h_series[-1 - pivot_len]:
                    self._hpivot = hh
            elif self._hpivot is None:
                self._hpivot = hh

        if len(self._lows) == pivot_len:
            ll = min(self._lows)
            self._l_series.append(ll)
            if len(self._l_series) > pivot_len:
                if ll == self._l_series[-1 - pivot_len]:
                    self._lpivot = ll
            elif self._lpivot is None:
                self._lpivot = ll

        self._band_atr.handle_bar(bar)
        if self._band_atr.initialized:
            if self._prev_band_atr is not None and self._prev_bar_hlc is not None:
                prev_high, prev_low, prev_close = self._prev_bar_hlc
                if self._hpivot is not None and self._lpivot is not None:
                    pivot0 = (prev_high + prev_low + prev_close) / 3.0
                    pivot = (self._lpivot + self._hpivot + pivot0) / 3.0
                    offset = self._prev_band_atr * float(self.config.atr_multiplier)
                    self._upper = pivot + offset
                    self._lower = pivot - offset
                    self._middle = pivot
                    self._bands_ready = True
            self._prev_band_atr = float(self._band_atr.value)

        self._short_atr.handle_bar(bar)
        self._long_atr.handle_bar(bar)
        self._dti.update(high=high, low=low, close=close)

        self._prev_bar_hlc = (high, low, close)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._h_series.clear()
        self._l_series.clear()
        self._hpivot = None
        self._lpivot = None
        self._prev_bar_hlc = None
        self._band_atr.reset()
        self._prev_band_atr = None
        self._short_atr.reset()
        self._long_atr.reset()
        self._dti.reset()
        self._upper = 0.0
        self._lower = 0.0
        self._middle = 0.0
        self._bands_ready = False
        self._exit_pending = False
