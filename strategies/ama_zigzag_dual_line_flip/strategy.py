from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _KaufmanAma:
    """Pine v2 Kaufman AMA (nAMA) from FMZ 3804."""

    def __init__(self, length: int, fast_end: int, slow_end: int) -> None:
        self.length = length
        self.nfast = 2.0 / (fast_end + 1)
        self.nslow = 2.0 / (slow_end + 1)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self.value: float | None = None

    def update(self, close: float, noise_series: deque[float]) -> float | None:
        self._closes.append(close)
        if len(noise_series) < self.length or len(self._closes) < self.length + 1:
            return None
        lag_close = self._closes[-(self.length + 1)]
        nsignal = abs(close - lag_close)
        nnoise = sum(list(noise_series)[-self.length :])
        nefratio = nsignal / nnoise if nnoise != 0.0 else 0.0
        nsmooth = (nefratio * (self.nfast - self.nslow) + self.nslow) ** 2
        if self.value is None:
            self.value = close
        else:
            self.value += nsmooth * (close - self.value)
        return self.value

    def reset(self) -> None:
        self._closes.clear()
        self.value = None


class _ZigzagAdaptiveLine:
    """Pine v2 fractal-dimension adaptive EMA (out/out2) from FMZ 3804."""

    def __init__(
        self,
        length: int,
        fc: int,
        sc: int,
        *,
        n12_h1: float | None = None,
        n12_l1: float | None = None,
    ) -> None:
        self.length = length
        self.fc = fc
        self.sc = sc
        self.len1 = length // 2
        self.w = math.log(2.0 / (sc + 1))
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self.dimen: float | None = None
        self.out: float | None = None
        self._n12_h1 = n12_h1
        self._n12_l1 = n12_l1

    def _highest(self, values: deque[float], length: int, offset: int = 0) -> float | None:
        end = len(values) - offset
        start = end - length
        if start < 0 or end <= 0:
            return None
        window = list(values)[start:end]
        return max(window) if window else None

    def _lowest(self, values: deque[float], length: int, offset: int = 0) -> float | None:
        end = len(values) - offset
        start = end - length
        if start < 0 or end <= 0:
            return None
        window = list(values)[start:end]
        return min(window) if window else None

    def short_window_hl(self) -> tuple[float, float] | None:
        h1 = self._highest(self._highs, self.len1)
        l1 = self._lowest(self._lows, self.len1)
        if h1 is None or l1 is None:
            return None
        return h1, l1

    def update(
        self,
        high: float,
        low: float,
        price: float,
        *,
        n12_primary_hl: tuple[float, float] | None = None,
        w_for_alpha: float | None = None,
    ) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        needed = self.length + self.len1 + 1
        if len(self._highs) < needed:
            return None

        h1 = self._highest(self._highs, self.len1)
        l1 = self._lowest(self._lows, self.len1)
        h2 = self._highest(self._highs, self.length, self.len1)
        l2 = self._lowest(self._lows, self.length, self.len1)
        h3 = self._highest(self._highs, self.length)
        l3 = self._lowest(self._lows, self.length)
        if None in (h1, l1, h2, l2, h3, l3):
            return None

        if n12_primary_hl is not None:
            ph, pl = n12_primary_hl
            n1 = (ph - pl) / self.len1
        else:
            n1 = (h1 - l1) / self.len1
        n2 = (h2 - l2) / self.len1
        n3 = (h3 - l3) / self.length
        if n1 > 0.0 and n2 > 0.0 and n3 > 0.0:
            dimen1 = (math.log(n1 + n2) - math.log(n3)) / math.log(2.0)
            self.dimen = dimen1
        elif self.dimen is None:
            return None

        assert self.dimen is not None
        w = self.w if w_for_alpha is None else w_for_alpha
        alpha1 = math.exp(w * (self.dimen - 1.0))
        oldalpha = 1.0 if alpha1 > 1.0 else (0.01 if alpha1 < 0.01 else alpha1)
        old_n = (2.0 - oldalpha) / oldalpha
        n_val = (((self.sc - self.fc) * (old_n - 1.0)) / (self.sc - 1.0)) + self.fc
        alpha_raw = 2.0 / (n_val + 1.0)
        floor_alpha = 2.0 / (self.sc + 1.0)
        alpha = floor_alpha if alpha_raw < floor_alpha else (1.0 if alpha_raw > 1.0 else alpha_raw)
        if self.out is None:
            self.out = price
        else:
            self.out = (1.0 - alpha) * self.out + alpha * price
        return self.out

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.dimen = None
        self.out = None


class AmaZigzagDualLineFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ama_length: PositiveInt = 10
    ama_fast_end: PositiveInt = 2
    ama_slow_end: PositiveInt = 30
    ama2_length: PositiveInt = 10
    ama2_fast_end: PositiveInt = 4
    ama2_slow_end: PositiveInt = 24
    zigzag_len: PositiveInt = 7
    zigzag_fc: PositiveInt = 4
    zigzag_sc: PositiveInt = 300
    zigzag2_len: PositiveInt = 31
    zigzag2_fc: PositiveInt = 40
    zigzag2_sc: PositiveInt = 300
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AmaZigzagDualLineFlip(Strategy):
    """Dual Kaufman AMA and zigzag adaptive line stance flip.

    FMZ index 3804 (Multi-cycle-Adaptive-Trend-Forecast-Strategy.md). Executable
    entries compare nAMA vs nAMA2 and out vs out2 without volume gating; fractal
    plots are omitted. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17 review: out2 uses first zigzag H1/L1 for N12 and the
    first zigzag ``w`` in ``alpha12``, matching Pine v2 executable lines.
    """

    def __init__(self, config: AmaZigzagDualLineFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ama = _KaufmanAma(int(config.ama_length), int(config.ama_fast_end), int(config.ama_slow_end))
        self._ama2 = _KaufmanAma(
            int(config.ama2_length),
            int(config.ama2_fast_end),
            int(config.ama2_slow_end),
        )
        self._zigzag = _ZigzagAdaptiveLine(int(config.zigzag_len), int(config.zigzag_fc), int(config.zigzag_sc))
        self._zigzag2 = _ZigzagAdaptiveLine(int(config.zigzag2_len), int(config.zigzag2_fc), int(config.zigzag2_sc))
        self._noise_series: deque[float] = deque()
        self._prev_close: float | None = None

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
        signal = self._advance(bar, trade=True)
        if signal is None or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if signal == "LONG" and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signal == "SHORT" and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = (high + low) / 2.0
        if self._prev_close is not None:
            self._noise_series.append(abs(close - self._prev_close))
        self._prev_close = close
        n_ama = self._ama.update(close, self._noise_series)
        n_ama2 = self._ama2.update(close, self._noise_series)
        out = self._zigzag.update(high, low, hl2)
        primary_hl = self._zigzag.short_window_hl()
        out2 = self._zigzag2.update(
            high,
            low,
            hl2,
            n12_primary_hl=primary_hl,
            w_for_alpha=self._zigzag.w,
        )
        if None in (n_ama, n_ama2, out, out2):
            return None
        if not trade:
            return None
        if n_ama > n_ama2 and out > out2:
            return "LONG"
        if n_ama < n_ama2 and out < out2:
            return "SHORT"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ama_zigzag_dual_line_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="ama_zigzag_dual_line_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ama.reset()
        self._ama2.reset()
        self._zigzag.reset()
        self._zigzag2.reset()
        self._noise_series.clear()
        self._prev_close = None
