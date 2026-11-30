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


STRATEGY_SLUG = "wave-trend-vwma-sized"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def vwma_signal(*, close: float, vwma_high: float, vwma_low: float) -> int:
    if close > vwma_high:
        return 1
    if close < vwma_low:
        return -1
    return 0


def size_multiplier(vwma_sig: int, is_long: bool) -> float:
    """Map VWMA band signal to Pine baseQty multiples (1x / 2x / 4x)."""
    if is_long:
        if vwma_sig == 1:
            return 1.0
        if vwma_sig == 0:
            return 0.5
        return 0.25
    if vwma_sig == -1:
        return 1.0
    if vwma_sig == 0:
        return 0.5
    return 0.25


class _VolumeWeightedMa:
    def __init__(self, period: int) -> None:
        self.period = period
        self._pv: deque[float] = deque(maxlen=period)
        self._vol: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float, volume: float) -> None:
        self._pv.append(price * volume)
        self._vol.append(volume)
        if len(self._pv) == self.period:
            total_vol = sum(self._vol)
            self.value = sum(self._pv) / total_vol if total_vol > 0.0 else price

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._pv.clear()
        self._vol.clear()
        self.value = None


class _WeightedMa:
    """Pine ``wma(source, length)`` for the no-volume VWMA fallback."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._prices: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, price: float) -> None:
        self._prices.append(price)
        if len(self._prices) < self.period:
            self.value = None
            return
        weights = range(1, self.period + 1)
        values = list(self._prices)
        self.value = sum(w * v for w, v in zip(weights, values, strict=True)) / sum(weights)

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._prices.clear()
        self.value = None


class WaveTrendVwmaSizedConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wt_channel_length: PositiveInt = 10
    wt_average_length: PositiveInt = 21
    wt_signal_length: PositiveInt = 4
    vwma_length: PositiveInt = 21
    use_volume: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class WaveTrendVwmaSized(Strategy):
    """LazyBear WaveTrend cross with VWMA-band position scaling.

    FMZ index 2946 (Wave-Trend-and-VWMA-Based-Trend-Following-Quant-Strategy.md).
    Enters on wt1/wt2 cross with order size scaled by close versus VWMA high/low
    bands (4x / 2x / 1x of base). Pine ``newTrades`` session gate is unused by
    orders; ``sess*_closeAll`` calls ``close_all`` every bar when enabled
    (broken source) — both omitted. Contract ``baseQty`` maps to managed
    ``order_fraction`` with the band multiple passed as a bounded
    ``strategy_size_multiplier`` (1 / 0.5 / 0.25) so the largest order equals
    ``order_fraction``. When ``use_volume`` is false, Pine switches to WMA.

    V3: sizing uses the Runtime exposure snapshot; flips close reduce-only first and
    open the new side once flat; an added ``stop_loss_pct`` from the actual entry
    latches reduce-only closes until flat.

    Changelog:
    - 2026-08-12: ``use_volume=false`` uses WMA bands (not equal-weight SMA).
    """

    def __init__(self, config: WaveTrendVwmaSizedConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.vwma_length)
        if config.use_volume:
            self._ma_close: _VolumeWeightedMa | _WeightedMa = _VolumeWeightedMa(length)
            self._ma_high: _VolumeWeightedMa | _WeightedMa = _VolumeWeightedMa(length)
            self._ma_low: _VolumeWeightedMa | _WeightedMa = _VolumeWeightedMa(length)
        else:
            self._ma_close = _WeightedMa(length)
            self._ma_high = _WeightedMa(length)
            self._ma_low = _WeightedMa(length)
        self._esa: float | None = None
        self._d: float | None = None
        self._tci: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.wt_signal_length))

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        prior = self._snapshot()
        self._update_indicators(bar)
        state = self._snapshot()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if prior is None or state is None or self._has_pending():
            return

        long_cross = crossed_over(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
        short_cross = crossed_under(prior["wt1"], prior["wt2"], state["wt1"], state["wt2"])
        if not long_cross and not short_cross:
            return

        close = bar.close.as_double()
        sig = vwma_signal(
            close=close,
            vwma_high=state["vwma_high"],
            vwma_low=state["vwma_low"],
        )
        entry = None
        closing = False
        if long_cross:
            closing = is_short
            if not is_long:
                mult = size_multiplier(sig, is_long=True)
                entry = (OrderSide.BUY, close, mult)
        elif short_cross:
            closing = is_long
            if not is_short:
                mult = size_multiplier(sig, is_long=False)
                entry = (OrderSide.SELL, close, mult)
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter(*entry)

    def _snapshot(self) -> dict[str, float] | None:
        if (
            not self._ma_close.initialized
            or not self._ma_high.initialized
            or not self._ma_low.initialized
            or self._tci is None
            or len(self._wt1_history) < self.config.wt_signal_length
        ):
            return None
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        assert self._ma_high.value is not None and self._ma_low.value is not None
        return {
            "wt1": float(self._tci),
            "wt2": float(wt2),
            "vwma_high": float(self._ma_high.value),
            "vwma_low": float(self._ma_low.value),
        }

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0

        if isinstance(self._ma_close, _VolumeWeightedMa):
            volume = bar.volume.as_double()
            self._ma_close.update(close, volume)
            assert isinstance(self._ma_high, _VolumeWeightedMa)
            assert isinstance(self._ma_low, _VolumeWeightedMa)
            self._ma_high.update(high, volume)
            self._ma_low.update(low, volume)
        else:
            self._ma_close.update(close)
            assert isinstance(self._ma_high, _WeightedMa)
            assert isinstance(self._ma_low, _WeightedMa)
            self._ma_high.update(high)
            self._ma_low.update(low)

        n1 = int(self.config.wt_channel_length)
        n2 = int(self.config.wt_average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._tci = ema_next(self._tci, ci, n2)
        if self._tci is not None:
            self._wt1_history.append(self._tci)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, multiplier: float) -> None:
        quantity = self._qty(price, multiplier)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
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
                strategy_size_multiplier=strategy_size_multiplier,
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ma_close.reset()
        self._ma_high.reset()
        self._ma_low.reset()
        self._esa = None
        self._d = None
        self._tci = None
        self._wt1_history.clear()
