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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-powertrend-vrange-30903"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def smoothrng_value(
    prev_close: float | None,
    close: float,
    avrng_ema: float | None,
    ac_ema: float | None,
    *,
    sampling_period: int,
    range_mult: float,
) -> tuple[float | None, float | None, float | None]:
    """Pine wbburgin_utils.smoothrng: double EMA on abs bar change, scaled."""
    if prev_close is None:
        return avrng_ema, ac_ema, None
    diff = abs(close - prev_close)
    avrng_ema = ema_next(avrng_ema, diff, sampling_period)
    if avrng_ema is None:
        return avrng_ema, ac_ema, None
    wper = sampling_period * 2 - 1
    ac_ema = ema_next(ac_ema, avrng_ema, wper)
    if ac_ema is None:
        return avrng_ema, ac_ema, None
    return avrng_ema, ac_ema, ac_ema * range_mult


def rngfilt_volumeadj(
    source: float,
    volume: float,
    prev_volume: float | None,
    smoothrng: float,
    prev_rngfilt: float | None,
) -> float:
    """Volume-tethered range filter from the Powertrend Pine source."""
    if prev_rngfilt is None:
        return source
    tether_up = volume > (prev_volume if prev_volume is not None else 0.0)
    if tether_up:
        candidate = source - smoothrng
        return prev_rngfilt if candidate < prev_rngfilt else candidate
    candidate = source + smoothrng
    return prev_rngfilt if candidate > prev_rngfilt else candidate


def trend_up_streak(prev_streak: float, base: float, prev_base: float | None) -> float:
    """Pine wbburgin_utils.trendUp consecutive rising-bar counter."""
    if prev_base is None:
        return 0.0
    if base > prev_base:
        return prev_streak + 1.0
    if base < prev_base:
        return 0.0
    return prev_streak


def source_signals(
    *,
    close: float,
    prev_close: float | None,
    hband: float,
    prev_hband: float | None,
    lowband: float,
    prev_lowband: float | None,
    trend_streak: float,
) -> tuple[bool, bool]:
    """Long entry on upward filter crossover; exit on downward crossunder."""
    uprng = trend_streak > 0.0
    crossed_up = (
        prev_close is not None
        and prev_hband is not None
        and prev_close <= prev_hband
        and close > hband
    )
    crossed_down = (
        prev_close is not None
        and prev_lowband is not None
        and prev_close >= prev_lowband
        and close < lowband
    )
    entry = uprng and crossed_up
    exit_signal = (not uprng) and crossed_down
    return entry, exit_signal


class TvPowertrendVrange30903Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sampling_period: PositiveInt = 200
    range_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 450
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TvPowertrendVrange30903Strategy(Strategy):
    """Volume-tethered Powertrend range filter with long-only band breakouts.

    Reimplements wbburgin smoothrng/trendUp locally. Enters long when the volume
    range filter streak is upward and close crosses above the upper band; closes on
    downward streak with close crossing below the lower band. Optional Pine filters
    (ADX, range supertrend, VWMA) default off and are omitted.
    """

    def __init__(self, config: TvPowertrendVrange30903Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close: float | None = None
        self._prev_volume: float | None = None
        self._avrng_ema: float | None = None
        self._ac_ema: float | None = None
        self._rngfilt: float | None = None
        self._prev_base: float | None = None
        self._trend_streak = 0.0
        self._prev_hband: float | None = None
        self._prev_lowband: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        entry, exit_signal = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit or exit_signal:
            if self._latch_exit(is_long):
                return
            is_long = False
        if not entry or is_long or self._has_pending():
            return
        self._enter(bar.close.as_double(), OrderSide.BUY)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        n = int(self.config.sampling_period)
        mult = float(self.config.range_multiplier)
        self._avrng_ema, self._ac_ema, smrng = smoothrng_value(
            self._prev_close,
            close,
            self._avrng_ema,
            self._ac_ema,
            sampling_period=n,
            range_mult=mult,
        )
        prev_close = self._prev_close
        self._prev_close = close
        if smrng is None:
            self._prev_volume = volume
            return None

        base = rngfilt_volumeadj(
            close,
            volume,
            self._prev_volume,
            smrng,
            self._rngfilt,
        )
        self._prev_volume = volume
        self._rngfilt = base
        hband = base + smrng
        lowband = base - smrng
        self._trend_streak = trend_up_streak(self._trend_streak, base, self._prev_base)
        self._prev_base = base
        if not trade:
            self._prev_hband = hband
            self._prev_lowband = lowband
            return None

        signals = source_signals(
            close=close,
            prev_close=prev_close,
            hband=hband,
            prev_hband=self._prev_hband,
            lowband=lowband,
            prev_lowband=self._prev_lowband,
            trend_streak=self._trend_streak,
        )
        self._prev_hband = hband
        self._prev_lowband = lowband
        return signals

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

    def _latch_exit(self, in_position: bool) -> bool:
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
        iid = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=iid, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=iid, strategy_id=self.id)
        )

    def _enter(self, price: float, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            c = self.config
            snapshot = account_exposure_snapshot(
                self.portfolio,
                self.cache,
                [c.instrument_id],
                fallback_price=price,
            )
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_close = None
        self._prev_volume = None
        self._avrng_ema = None
        self._ac_ema = None
        self._rngfilt = None
        self._prev_base = None
        self._trend_streak = 0.0
        self._prev_hband = None
        self._prev_lowband = None
        self._exit_pending = False
