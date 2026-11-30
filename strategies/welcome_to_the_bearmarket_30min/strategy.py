from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan
from math import pi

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "welcome-to-the-bearmarket-30min"


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class RollingMean:
    """Return a simple moving average after a complete source window."""

    def __init__(self, length: int) -> None:
        self.values: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.values.maxlen:
            return None
        return sum(self.values) / len(self.values)


class RsiState:
    """Calculate Pine-compatible RSI from Wilder-smoothed source changes."""

    def __init__(self, length: int) -> None:
        self.up = WilderAverage(length)
        self.down = WilderAverage(length)
        self.previous: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        average_up = self.up.update(max(change, 0.0))
        average_down = self.down.update(max(-change, 0.0))
        if average_up is None or average_down is None:
            return None
        if average_down == 0.0:
            return 100.0
        if average_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_up / average_down)


class AdxState:
    """Calculate the source's classic or Masanakamura ADX branch."""

    def __init__(self, length: int, mode: str) -> None:
        self.length = length
        self.mode = mode
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.true_range = WilderAverage(length)
        self.plus_dm = WilderAverage(length)
        self.minus_dm = WilderAverage(length)
        self.dx = WilderAverage(length)
        self.masa_dx = RollingMean(length)
        self.smoothed_true_range = 0.0
        self.smoothed_plus = 0.0
        self.smoothed_minus = 0.0

    def update(self, *, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        if self.previous_high is None or self.previous_low is None or self.previous_close is None:
            self.previous_high = high
            self.previous_low = low
            self.previous_close = close
            return None
        up = high - self.previous_high
        down = self.previous_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close

        if self.mode == "MASANAKAMURA":
            self.smoothed_true_range += true_range - self.smoothed_true_range / self.length
            self.smoothed_plus += plus_dm - self.smoothed_plus / self.length
            self.smoothed_minus += minus_dm - self.smoothed_minus / self.length
            if self.smoothed_true_range == 0.0:
                return None
            plus = 100.0 * self.smoothed_plus / self.smoothed_true_range
            minus = 100.0 * self.smoothed_minus / self.smoothed_true_range
            total = plus + minus
            adx = self.masa_dx.update(100.0 * abs(plus - minus) / total if total else 0.0)
            return None if adx is None else (plus, minus, adx)

        average_tr = self.true_range.update(true_range)
        average_plus = self.plus_dm.update(plus_dm)
        average_minus = self.minus_dm.update(minus_dm)
        if average_tr is None or average_plus is None or average_minus is None or average_tr == 0.0:
            return None
        plus = 100.0 * average_plus / average_tr
        minus = 100.0 * average_minus / average_tr
        total = plus + minus
        adx = self.dx.update(100.0 * abs(plus - minus) / total if total else 0.0)
        return None if adx is None else (plus, minus, adx)


class AdaptiveCloud:
    """Track the source's Hilbert-derived adaptive KAMA slope."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.sources: deque[float] = deque(maxlen=max(length + 1, 7))
        self.smooth: deque[float] = deque(maxlen=7)
        self.detrender: deque[float] = deque(maxlen=7)
        self.i1: deque[float] = deque(maxlen=7)
        self.q1: deque[float] = deque(maxlen=7)
        self.mesa_period = 0.0
        self.i2 = 0.0
        self.q2 = 0.0
        self.re = 0.0
        self.im = 0.0
        self.phase = 0.0
        self.kama = 0.0
        self.initialized = False

    @staticmethod
    def _lag(values: deque[float], bars: int) -> float:
        return values[-1 - bars] if len(values) > bars else 0.0

    def _hilbert(self, values: deque[float]) -> float:
        current = self._lag(values, 0)
        return (
            0.0962 * current
            + 0.5769 * self._lag(values, 2)
            - 0.5769 * self._lag(values, 4)
            - 0.0962 * self._lag(values, 6)
        )

    def update(self, close: float) -> bool | None:
        previous_kama = self.kama if self.initialized else None
        self.sources.append(close)
        smooth = (
            4.0 * close
            + 3.0 * self._lag(self.sources, 1)
            + 2.0 * self._lag(self.sources, 2)
            + self._lag(self.sources, 3)
        ) / 10.0
        self.smooth.append(smooth)
        multiplier = 0.075 * self.mesa_period + 0.54
        self.detrender.append(self._hilbert(self.smooth) * multiplier)
        current_i1 = self._lag(self.detrender, 3)
        self.i1.append(current_i1)
        current_q1 = self._hilbert(self.detrender) * multiplier
        self.q1.append(current_q1)
        ji = self._hilbert(self.i1) * multiplier
        jq = self._hilbert(self.q1) * multiplier
        raw_i2 = current_i1 - jq
        raw_q2 = current_q1 + ji
        previous_i2 = self.i2
        previous_q2 = self.q2
        self.i2 = 0.2 * raw_i2 + 0.8 * previous_i2
        self.q2 = 0.2 * raw_q2 + 0.8 * previous_q2
        raw_re = self.i2 * previous_i2 + self.q2 * previous_q2
        raw_im = self.i2 * previous_q2 - self.q2 * previous_i2
        self.re = 0.2 * raw_re + 0.8 * self.re
        self.im = 0.2 * raw_im + 0.8 * self.im
        new_period = self.mesa_period
        if self.re != 0.0 and self.im != 0.0:
            new_period = 2.0 * pi / atan(self.im / self.re)
        if self.mesa_period != 0.0:
            new_period = min(new_period, 1.5 * self.mesa_period)
            new_period = max(new_period, 0.67 * self.mesa_period)
        new_period = min(max(new_period, 6.0), 50.0)
        self.mesa_period = 0.2 * new_period + 0.8 * self.mesa_period
        new_phase = 180.0 / pi * atan(current_q1 / current_i1) if current_i1 != 0.0 else 0.0
        delta_phase = max(self.phase - new_phase, 1.0)
        self.phase = new_phase

        changes = [
            abs(self.sources[index] - self.sources[index - 1])
            for index in range(1, len(self.sources))
        ]
        if len(self.sources) <= self.length:
            efficiency = 0.0
        else:
            denominator = sum(changes[-self.length :])
            efficiency = abs(close - self.sources[-1 - self.length]) / denominator if denominator else 0.0
        fast_alpha = max(efficiency / delta_phase, efficiency * 0.1)
        slow_alpha = fast_alpha / 2.0
        alpha = ((efficiency * (slow_alpha - fast_alpha)) + fast_alpha) ** 2
        self.kama = alpha * close + (1.0 - alpha) * self.kama
        self.initialized = True
        if previous_kama is None:
            return None
        return self.kama > previous_kama


def source_conditions(
    *,
    short_atr: bool,
    long_atr: bool,
    short_adx: bool,
    long_adx: bool,
    oversold_rsi: bool,
    long_cloud: bool,
    short_vwap_cross: bool,
    long_vwap_cross: bool,
) -> tuple[bool, bool]:
    """Return the source short-entry and close conditions with Pine precedence."""
    short_condition = (short_atr and short_adx and not oversold_rsi) or (
        short_vwap_cross and not oversold_rsi and long_cloud and long_atr and long_adx
    )
    close_condition = long_atr or oversold_rsi or long_vwap_cross
    return short_condition, close_condition


def short_stop_hit(*, high: float, entry_price: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the short percentage stop.

    Compared scaled by 100 so the exact boundary is not lost to float rounding.
    """
    return high * 100.0 >= entry_price * (100.0 + stop_loss_pct)


class BearMarketSignal:
    """Convert completed 30-minute bars into the source's short and close states."""

    def __init__(
        self,
        *,
        pivot_period: int,
        atr_factor: float,
        atr_period: int,
        cloud_length: int,
        adx_mode: str,
        adx_length: int,
        adx_threshold: float,
        rsi_length: int,
        rsi_vwap_length: int,
    ) -> None:
        self.pivot_period = pivot_period
        self.atr_factor = atr_factor
        self.adx_threshold = adx_threshold
        self.pivots: deque[tuple[float, float]] = deque(maxlen=2 * pivot_period + 1)
        self.atr = WilderAverage(atr_period)
        self.adx = AdxState(adx_length, adx_mode)
        self.price_rsi = RsiState(rsi_length)
        self.vwap_rsi = RsiState(rsi_vwap_length)
        self.cloud = AdaptiveCloud(cloud_length)
        self.previous_close: float | None = None
        self.center: float | None = None
        self.trailing_up: float | None = None
        self.trailing_down: float | None = None
        self.trend = 1
        self.vwap_day: int | None = None
        self.cumulative_price_volume = 0.0
        self.cumulative_volume = 0.0
        self.previous_vwap_rsi: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp_ns: int,
    ) -> tuple[bool, bool]:
        """Update all source indicators and return entry and close booleans."""
        self.pivots.append((high, low))
        pivot_high, pivot_low = self._confirmed_pivots()
        last_pivot = pivot_high if pivot_high is not None else pivot_low
        if last_pivot is not None:
            self.center = last_pivot if self.center is None else (self.center * 2.0 + last_pivot) / 3.0

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(true_range, abs(high - self.previous_close), abs(low - self.previous_close))
        atr = self.atr.update(true_range)
        up = None if self.center is None or atr is None else self.center - self.atr_factor * atr
        down = None if self.center is None or atr is None else self.center + self.atr_factor * atr
        previous_up = self.trailing_up
        previous_down = self.trailing_down
        if up is not None:
            self.trailing_up = max(up, previous_up) if previous_up is not None and self.previous_close is not None and self.previous_close > previous_up else up
        if down is not None:
            self.trailing_down = min(down, previous_down) if previous_down is not None and self.previous_close is not None and self.previous_close < previous_down else down
        if previous_down is not None and close > previous_down:
            self.trend = 1
        elif previous_up is not None and close < previous_up:
            self.trend = -1

        adx = self.adx.update(high=high, low=low, close=close)
        price_rsi = self.price_rsi.update(high)
        long_cloud = self.cloud.update(close)
        current_day = timestamp_ns // 86_400_000_000_000
        if current_day != self.vwap_day:
            self.vwap_day = current_day
            self.cumulative_price_volume = 0.0
            self.cumulative_volume = 0.0
        self.cumulative_price_volume += close * volume
        self.cumulative_volume += volume
        vwap = close if self.cumulative_volume == 0.0 else self.cumulative_price_volume / self.cumulative_volume
        current_vwap_rsi = self.vwap_rsi.update(vwap)
        long_vwap_cross = (
            self.previous_vwap_rsi is not None
            and current_vwap_rsi is not None
            and self.previous_vwap_rsi <= 13.0 < current_vwap_rsi
        )
        short_vwap_cross = (
            self.previous_vwap_rsi is not None
            and current_vwap_rsi is not None
            and self.previous_vwap_rsi >= 68.0 > current_vwap_rsi
        )
        if current_vwap_rsi is not None:
            self.previous_vwap_rsi = current_vwap_rsi
        self.previous_close = close

        plus = minus = adx_value = None
        if adx is not None:
            plus, minus, adx_value = adx
        short_adx = adx_value is not None and minus is not None and plus is not None and minus > plus and adx_value > self.adx_threshold
        long_adx = adx_value is not None and minus is not None and plus is not None and plus > minus and adx_value > self.adx_threshold
        return source_conditions(
            short_atr=self.trend == -1,
            long_atr=self.trend == 1,
            short_adx=short_adx,
            long_adx=long_adx,
            oversold_rsi=price_rsi is not None and price_rsi <= 30.0,
            long_cloud=long_cloud is True,
            short_vwap_cross=short_vwap_cross,
            long_vwap_cross=long_vwap_cross,
        )

    def _confirmed_pivots(self) -> tuple[float | None, float | None]:
        """Return a center pivot only after both right-side windows close."""
        if len(self.pivots) < self.pivots.maxlen:
            return None, None
        values = list(self.pivots)
        candidate_high, candidate_low = values[self.pivot_period]
        pivot_high = candidate_high if candidate_high == max(high for high, _ in values) else None
        pivot_low = candidate_low if candidate_low == min(low for _, low in values) else None
        return pivot_high, pivot_low


class WelcomeToTheBearmarket30MinConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 363564 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "30-MINUTE-LAST-INTERNAL"
    pivot_period: PositiveInt = 2
    atr_factor: PositiveFloat = 10.0
    atr_period: PositiveInt = 14
    cloud_length: PositiveInt = 2
    adx_mode: str = "CLASSIC"
    adx_length: PositiveInt = 17
    adx_threshold: PositiveFloat = 14.0
    rsi_length: PositiveInt = 51
    rsi_source: str = "HIGH"
    rsi_vwap_length: PositiveInt = 22
    stop_loss_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 3.0
    order_fraction: PositiveFloat = 0.2131
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.27


class WelcomeToTheBearmarket30Min(Strategy):
    """Run the FMZ 363564 short-only bear-market strategy on completed bars.

    Managed runtime contract: the source's fixed 1-unit short is mapped to
    order_fraction of initial_capital x leverage (1 BTC at the benchmark-window
    median close) and every opening goes through the shared capital-fraction decision
    with the Runtime exposure snapshot (_qty). The source six-percent stop is
    measured from the actual average entry (avg_px_open) on completed bars, also
    after a restart; a position without a strategy record, or an unexpected long, is
    closed. Stop exits cancel open orders and close reduce-only, latched until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop with
    restart rebuild and exit latch.
    """

    def __init__(self, config: WelcomeToTheBearmarket30MinConfig) -> None:
        super().__init__(config)
        if config.adx_mode not in {"CLASSIC", "MASANAKAMURA"}:
            raise ValueError("adx_mode must be CLASSIC or MASANAKAMURA")
        if config.rsi_source != "HIGH":
            raise ValueError("rsi_source must be HIGH")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self._exit_pending = False

    def _new_signal(self) -> BearMarketSignal:
        """Return fresh indicator state for startup and engine resets."""
        return BearMarketSignal(
            pivot_period=self.config.pivot_period,
            atr_factor=self.config.atr_factor,
            atr_period=self.config.atr_period,
            cloud_length=self.config.cloud_length,
            adx_mode=self.config.adx_mode,
            adx_length=self.config.adx_length,
            adx_threshold=self.config.adx_threshold,
            rsi_length=self.config.rsi_length,
            rsi_vwap_length=self.config.rsi_vwap_length,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        short_condition, close_condition = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            volume=bar.volume.as_double(),
            timestamp_ns=bar.ts_event,
        )
        if not allow_orders:
            return
        iid = self.config.instrument_id
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_short or self.portfolio.is_net_long(iid)
        stop_hit = (
            in_position
            and not self._exit_pending
            and self._stop_hit(bar.high.as_double(), is_short=is_short)
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_short = in_position = False
        if self._has_pending_orders():
            return
        if is_short and close_condition:
            self.close_all_positions(iid, reduce_only=True)
        elif not in_position and short_condition:
            self._enter_short(close)

    def _stop_hit(self, high: float, *, is_short: bool) -> bool:
        """Source percent stop from the actual average entry; exit when it is unknown."""
        if not is_short:
            # Short-only strategy: an unexpected long is closed rather than held.
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return short_stop_hit(
            high=high, entry_price=entry, stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_short(self, reference_price: float) -> None:
        """Submit the managed-size short entry at the signal bar reference price."""
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self._exit_pending = False
