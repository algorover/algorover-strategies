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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _AzlemaSignal:
    """FMZ AZLEMA EC/EMA cross with optional cosine or I-Q IFM period selection."""

    def __init__(
        self,
        *,
        period: int,
        adaptive_method: str,
        ifm_range: int,
        gain_limit: int,
        threshold: float,
    ) -> None:
        self.period = period
        self.adaptive_method = adaptive_method
        self.ifm_range = ifm_range
        self.gain_limit = gain_limit
        self.threshold = threshold
        self.sources: deque[float] = deque(maxlen=109)
        window = int(ifm_range) + 1
        self.iq_deltas: deque[float] = deque(maxlen=window)
        self.cos_deltas: deque[float] = deque(maxlen=window)
        self.prev_v1 = 0.0
        self.prev_s2 = 0.0
        self.prev_s3 = 0.0
        self.prev_inst_c: float | None = None
        self.prev_inst_iq: float | None = None
        self.prev_len_c = 0.0
        self.prev_len_iq = 0.0
        self.prev_ema = 0.0
        self.prev_ec = 0.0
        self.prev_difference: float | None = None
        self._iq_enabled = adaptive_method in {"iq_ifm", "average"}
        self._cos_enabled = adaptive_method in {"cos_ifm", "average"}

    def update(self, source: float) -> str | None:
        self.sources.append(source)
        if self._cos_enabled:
            self._update_cos_ifm(source)
        if self._iq_enabled and self.adaptive_method in {"iq_ifm", "average"}:
            self._update_iq_ifm(source)

        effective_period = self._effective_period()
        if effective_period is None or effective_period < 1:
            self.prev_difference = None
            return None

        alpha = 2.0 / (effective_period + 1.0)
        ema = alpha * source + (1.0 - alpha) * self.prev_ema
        least_error = 1_000_000.0
        best_gain = 0.0
        for index in range(-self.gain_limit, self.gain_limit + 1):
            gain = index / 10.0
            candidate = alpha * (ema + gain * (source - self.prev_ec)) + (
                1.0 - alpha
            ) * self.prev_ec
            error = abs(source - candidate)
            if error < least_error:
                least_error = error
                best_gain = gain

        ec = alpha * (ema + best_gain * (source - self.prev_ec)) + (
            1.0 - alpha
        ) * self.prev_ec
        difference = ec - ema
        signal = None
        threshold_passed = source != 0.0 and 100.0 * least_error / source > self.threshold
        if self.prev_difference is not None and threshold_passed:
            if difference > 0.0 and self.prev_difference <= 0.0:
                signal = "LONG"
            elif difference < 0.0 and self.prev_difference >= 0.0:
                signal = "SHORT"

        self.prev_ema = ema
        self.prev_ec = ec
        self.prev_difference = difference
        return signal

    def _effective_period(self) -> int | None:
        if self.adaptive_method == "off":
            return self.period
        if self.adaptive_method == "cos_ifm":
            return self._cos_period()
        if self.adaptive_method == "iq_ifm":
            return self._iq_period()
        if self.adaptive_method == "average":
            cos_period = self._cos_period()
            iq_period = self._iq_period()
            if cos_period is None or iq_period is None:
                return None
            return round((cos_period + iq_period) / 2.0)
        return self.period

    def _update_cos_ifm(self, source: float) -> None:
        if len(self.sources) <= 7:
            return
        v1 = source - self.sources[-8]
        s2 = 0.2 * (self.prev_v1 + v1) ** 2 + 0.8 * self.prev_s2
        s3 = 0.2 * (self.prev_v1 - v1) ** 2 + 0.8 * self.prev_s3
        v2 = math.sqrt(s3 / s2) if s2 != 0.0 else 0.0
        delta = 2.0 * math.atan(v2) if s3 != 0.0 else 0.0
        self.cos_deltas.append(delta)
        self.prev_v1 = v1
        self.prev_s2 = s2
        self.prev_s3 = s3

    def _update_iq_ifm(self, source: float) -> None:
        if len(self.sources) <= 7:
            return
        imult = 0.635
        qmult = 0.338
        p = source - self.sources[-8]
        prev_inphase = getattr(self, "_prev_inphase", 0.0)
        prev_quadrature = getattr(self, "_prev_quadrature", 0.0)
        prev_re = getattr(self, "_prev_re", 0.0)
        prev_im = getattr(self, "_prev_im", 0.0)
        inphase = 1.25 * (p - imult * self.sources[-3]) + imult * prev_inphase
        quadrature = self.sources[-3] - qmult * p + qmult * prev_quadrature
        re = 0.2 * (inphase * prev_inphase + quadrature * prev_quadrature) + 0.8 * prev_re
        im = 0.2 * (inphase * prev_quadrature - prev_inphase * quadrature) + 0.8 * prev_im
        delta = math.atan(im / re) if re != 0.0 else 0.0
        self.iq_deltas.append(delta)
        self._prev_inphase = inphase
        self._prev_quadrature = quadrature
        self._prev_re = re
        self._prev_im = im

    def _cos_period(self) -> int | None:
        window = self.ifm_range + 1
        if len(self.cos_deltas) < window:
            return None
        accumulated = 0.0
        instantaneous: float | None = None
        for index, historical_delta in enumerate(reversed(self.cos_deltas)):
            if index >= window:
                break
            accumulated += historical_delta
            if accumulated > 2.0 * math.pi and instantaneous is None:
                instantaneous = float(index - 1)
        if instantaneous is None:
            instantaneous = self.prev_inst_c
        if instantaneous is None:
            return None
        length = 0.25 * instantaneous + 0.75 * self.prev_len_c
        self.prev_inst_c = instantaneous
        self.prev_len_c = length
        return round(length)

    def _iq_period(self) -> int | None:
        window = self.ifm_range + 1
        if len(self.iq_deltas) < window:
            return None
        accumulated = 0.0
        instantaneous: float | None = None
        for index, historical_delta in enumerate(reversed(self.iq_deltas)):
            if index >= window:
                break
            accumulated += historical_delta
            if accumulated > 2.0 * math.pi and instantaneous is None:
                instantaneous = float(index)
        if instantaneous is None:
            instantaneous = self.prev_inst_iq
        if instantaneous is None:
            return None
        length = 0.25 * instantaneous + 0.75 * self.prev_len_iq
        self.prev_inst_iq = instantaneous
        self.prev_len_iq = length
        return round(length)

    def reset(self) -> None:
        self.sources.clear()
        self.iq_deltas.clear()
        self.cos_deltas.clear()
        self.prev_v1 = 0.0
        self.prev_s2 = 0.0
        self.prev_s3 = 0.0
        self.prev_inst_c = None
        self.prev_inst_iq = None
        self.prev_len_c = 0.0
        self.prev_len_iq = 0.0
        self.prev_ema = 0.0
        self.prev_ec = 0.0
        self.prev_difference = None


class AzlemaCosIfmTrailBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 20
    adaptive_method: str = "cos_ifm"
    ifm_range: PositiveInt = 50
    gain_limit: PositiveInt = 8
    threshold: PositiveFloat = 0.05
    fixed_sl_points: PositiveFloat = 70.0
    fixed_tp_points: PositiveFloat = 10.0
    trail_activation_points: PositiveFloat = 15.0
    warmup_days: PositiveInt = 30


class AzlemaCosIfmTrailBracketFlip(Strategy):
    """Cosine IFM adaptive AZLEMA cross flip with point-based trail bracket.

    FMZ index 5275 (Adaptive-Zero-Lag-EMA-Trading-Strategy.md).
    Executable Pine: ``crossover(EC, EMA)`` / ``crossunder`` gated by error threshold;
    ``strategy.exit`` uses ``loss=fixedSL``, ``trail_points=fixedTP``,
    ``trail_offset=15``.     Pine point distances converted at entry to price fractions.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces
    Pine risk/lot sizing; date-range and secType inputs omitted.
    2026-08-20: Cos/I-Q IFM period loops cap at ``ifm_range+1`` deltas (Pine ``0..range``),
    not the prior hard-coded 101-bar window.
    """

    def __init__(self, config: AzlemaCosIfmTrailBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self._stop_price = 0.0
        self._trail_active = False
        self._best_price = 0.0

    def _new_signal(self) -> _AzlemaSignal:
        return _AzlemaSignal(
            period=int(self.config.period),
            adaptive_method=self.config.adaptive_method,
            ifm_range=int(self.config.ifm_range),
            gain_limit=int(self.config.gain_limit),
            threshold=float(self.config.threshold),
        )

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
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if allow_orders and (is_long or is_short):
            self._update_trail(is_long=is_long, high=high, low=low, close=close)
            if self._stop_hit(is_long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = is_short = False
                self._reset_bracket()

        side = self.signal.update(close)
        if not allow_orders or side is None or self._has_pending():
            return

        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(OrderSide.BUY if side == "LONG" else OrderSide.SELL, close)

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
        sl_frac = float(self.config.fixed_sl_points) / price
        self._stop_price = price * (1.0 - sl_frac) if side == OrderSide.BUY else price * (1.0 + sl_frac)
        self._trail_active = False
        self._best_price = price

    def _update_trail(self, *, is_long: bool, high: float, low: float, close: float) -> None:
        entry = self._average_entry() or self._best_price
        if entry <= 0.0:
            return
        activate = float(self.config.trail_activation_points) / entry
        trail = float(self.config.fixed_tp_points) / entry
        if is_long:
            self._best_price = max(self._best_price, high)
            if not self._trail_active and self._best_price >= entry * (1.0 + activate):
                self._trail_active = True
            if self._trail_active:
                self._stop_price = max(self._stop_price, self._best_price * (1.0 - trail))
        else:
            self._best_price = min(self._best_price, low) if self._best_price > 0.0 else low
            if not self._trail_active and self._best_price <= entry * (1.0 - activate):
                self._trail_active = True
            if self._trail_active:
                self._stop_price = min(self._stop_price, self._best_price * (1.0 + trail))

    def _stop_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._trail_active = False
        self._best_price = 0.0

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        pos = positions[0]
        return float(pos.avg_px_open) if pos.avg_px_open else 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity is not None else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional is not None else None)
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "actual_notional": minimums.actual_notional, "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._reset_bracket()
