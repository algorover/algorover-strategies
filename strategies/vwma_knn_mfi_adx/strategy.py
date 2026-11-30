from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwma-knn-mfi-adx"


class _VolumeWeightedMa:
    def __init__(self, period: int) -> None:
        self.period = period
        self._pv: deque[float] = deque(maxlen=period)
        self._vol: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.prev_value: float | None = None

    def update(self, price: float, volume: float) -> None:
        if self.value is not None:
            self.prev_value = self.value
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
        self.value = self.prev_value = None


class _WilderRma:
    """Pine custom ``_rma``: first bar is ``src/length`` (nz prior = 0), then Wilder."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._initialized = False

    def update(self, src: float) -> float:
        if not self._initialized:
            # Matches FMZ Pine: ((length - 1) * nz(out[1]) + src) / length with nz=0.
            self.value = src / self.length
            self._initialized = True
        else:
            self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._initialized = False


class _DmiAdx:
    def __init__(self, length: int, smooth: int) -> None:
        self._length = length
        self._smooth = smooth
        self._tr_rma = _WilderRma(length)
        self._plus_rma = _WilderRma(length)
        self._minus_rma = _WilderRma(length)
        self._adx_rma = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr_rma.update(tr)
        plus = 0.0 if trur == 0.0 else 100.0 * self._plus_rma.update(plus_dm) / trur
        minus = 0.0 if trur == 0.0 else 100.0 * self._minus_rma.update(minus_dm) / trur
        denom = plus + minus
        dx = 0.0 if denom == 0.0 else abs(plus - minus) / denom
        self.adx = 100.0 * self._adx_rma.update(dx)
        self._initialized = True
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._adx_rma.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class _RollingMfi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_ohlc4: float | None = None
        self._up_terms: deque[float] = deque(maxlen=length)
        self._down_terms: deque[float] = deque(maxlen=length)
        self.value = 50.0
        self._initialized = False

    def update(self, ohlc4: float, volume: float) -> None:
        if self._prev_ohlc4 is None:
            self._prev_ohlc4 = ohlc4
            return
        change = ohlc4 - self._prev_ohlc4
        up_term = 0.0 if change <= 0.0 else ohlc4 * volume
        down_term = 0.0 if change >= 0.0 else ohlc4 * volume
        self._up_terms.append(up_term)
        self._down_terms.append(down_term)
        if len(self._up_terms) == self.length:
            up_sum = sum(self._up_terms)
            down_sum = sum(self._down_terms)
            if down_sum == 0.0:
                self.value = 100.0
            elif up_sum == 0.0:
                self.value = 0.0
            else:
                self.value = 100.0 - (100.0 / (1.0 + up_sum / down_sum))
            self._initialized = True
        self._prev_ohlc4 = ohlc4

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._prev_ohlc4 = None
        self._up_terms.clear()
        self._down_terms.clear()
        self.value = 50.0
        self._initialized = False


class _KnnFilter:
    def __init__(self, k: int) -> None:
        self.k = k
        self._p1_hist: list[float] = [0.0]
        self._p2_hist: list[float] = [0.0]
        self._result_hist: list[float] = [0.0]
        self._prev_p1 = 0.0
        self._prev_p2 = 0.0
        self._prev_src = 0.0

    def store_on_signal(self, p1: float, p2: float, src: float) -> None:
        outcome = 1.0 if src >= self._prev_src else -1.0
        self._p1_hist.append(self._prev_p1)
        self._p2_hist.append(self._prev_p2)
        self._result_hist.append(outcome)
        self._prev_p1 = p1
        self._prev_p2 = p2
        self._prev_src = src

    def predict(self, p1: float, p2: float) -> float:
        distances: list[float] = []
        for i in range(len(self._p1_hist)):
            d = math.sqrt((p1 - self._p1_hist[i]) ** 2 + (p2 - self._p2_hist[i]) ** 2)
            distances.append(d)
        if not distances:
            return 0.0
        sorted_dist = sorted(distances)
        k_eff = min(self.k, len(sorted_dist))
        threshold = max(sorted_dist[:k_eff])
        total = 0.0
        for i, dist in enumerate(distances):
            if dist <= threshold:
                total += self._result_hist[i]
        return total

    def reset(self) -> None:
        self._p1_hist = [0.0]
        self._p2_hist = [0.0]
        self._result_hist = [0.0]
        self._prev_p1 = self._prev_p2 = self._prev_src = 0.0


class VwmaKnnMfiAdxConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 13
    slow_length: PositiveInt = 19
    filter_length: PositiveInt = 13
    filter_smoothing: PositiveInt = 6
    knn_neighbors: PositiveInt = 23
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38

class VwmaKnnMfiAdx(Strategy):
    """VWMA crossover entries filtered by hand-rolled kNN on MFI and ADX.

    Pine defaults ``SRC`` to ``open``. kNN storage fires on VWMA cross events;
    the filter sums signed outcomes of the k smallest Euclidean neighbours in
    (ADX, MFI) space. Long when fast crosses above slow and filter >= 0; short
    when fast crosses below slow and filter < 0. Wilder-style DMI/ADX and Pine
    rolling MFI are hand-rolled.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy 100%-equity
    ``notional_fraction`` sizing maps to ``leverage × order_fraction`` of
    ``initial_capital``. A reversal closes the open position reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders. The
    source has no loss exit, so a ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on completed bars; it cancels open orders and closes
    reduce-only, latched until flat with nothing pending.

    Changelog:
    - 2026-08-12: Match Pine custom ``_rma`` first sample (``src/length``) and
      strict ``crossover``/``crossunder`` comparisons for VWMA crosses.
    - 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
      percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: VwmaKnnMfiAdxConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _VolumeWeightedMa(int(config.fast_length))
        self._slow = _VolumeWeightedMa(int(config.slow_length))
        self._dmi = _DmiAdx(int(config.filter_length), int(config.filter_smoothing))
        self._mfi = _RollingMfi(int(config.filter_length))
        self._knn = _KnnFilter(int(config.knn_neighbors))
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_signal:
            if is_short:
                self._deferred_entry = (OrderSide.BUY, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_long:
                self._open(OrderSide.BUY, close)
            return
        if short_signal:
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close)
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_short:
                self._open(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0

        prev_fast = self._fast.value
        prev_slow = self._slow.value
        self._fast.update(open_, volume)
        self._slow.update(open_, volume)
        self._dmi.update(high, low, close)
        self._mfi.update(ohlc4, volume)

        long_signal = short_signal = False
        if (
            self._fast.initialized
            and self._slow.initialized
            and self._dmi.initialized
            and self._mfi.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            long_cross = prev_fast < prev_slow and self._fast.value > self._slow.value
            short_cross = prev_fast > prev_slow and self._fast.value < self._slow.value
            if long_cross or short_cross:
                self._knn.store_on_signal(self._dmi.adx, self._mfi.value, open_)
            knn_filter = self._knn.predict(self._dmi.adx, self._mfi.value)
            if long_cross and knn_filter >= 0.0:
                long_signal = True
            if short_cross and knn_filter < 0.0:
                short_signal = True
        return long_signal, short_signal

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> bool:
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
        self._fast.reset()
        self._slow.reset()
        self._dmi.reset()
        self._mfi.reset()
        self._knn.reset()
        self._exit_pending = False
        self._deferred_entry = None
