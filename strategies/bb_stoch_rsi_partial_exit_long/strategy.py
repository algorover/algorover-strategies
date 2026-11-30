from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._avg_gain = sum(self._seed_gains) / self.length
            self._avg_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self.length
            self._avg_loss = (self._avg_loss * weight + loss) / self.length
        if self._avg_loss == 0.0:
            self.value = 100.0
        elif self._avg_gain == 0.0:
            self.value = 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None
        self.value = None


class BbStochRsiPartialExitLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_deviation: PositiveFloat = 2.0
    stoch_length: PositiveInt = 14
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    stoch_entry_max: PositiveFloat = 20.0
    stoch_exit_min: PositiveFloat = 70.0
    rsi_length: PositiveInt = 14
    rsi_entry_max: PositiveFloat = 30.0
    partial_exit_pct: PositiveFloat = 50.0
    warmup_days: PositiveInt = 30


class BbStochRsiPartialExitLong(Strategy):
    """BB lower-band long with stochastic and RSI; partial exit on divergence.

    FMZ index 4247 (Quantitative-Trend-Tracking-Strategy-Based-on-Multiple-Technical-
    Indicators.md). Long when close<lower BB, K<20 with K>D, and RSI<30. Close 50%
    when K crosses above 70 with bearish RSI divergence (rising highs/lows, falling
    RSI). Long-only. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces the Pine default qty.
    Review 2026-08-18: ``_k_hist`` maxlen must equal ``stoch_smooth_d`` so %D initializes.
    """

    def __init__(self, config: BbStochRsiPartialExitLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._highs: deque[float] = deque(maxlen=int(config.stoch_length))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_length))
        self._raw_k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth_d))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_rsi: float | None = None
        self._entry_qty = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state = self._advance(bar, trade=True)
        if state is None:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and state["partial_exit"] and not self._has_pending():
            self._partial_close(float(self.config.partial_exit_pct))

        if self._has_pending():
            return

        if state["entry_signal"] and not is_long:
            qty = self._qty(close)
            if qty is None:
                return
            self._entry_qty = float(qty)
            self._enter(OrderSide.BUY, close, quantity=qty)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_rsi = self._prev_rsi

        rsi = self._rsi.update(close)
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        raw_k = self._raw_stoch_k()
        if raw_k is not None:
            self._raw_k_hist.append(raw_k)
        k = None
        d = None
        if len(self._raw_k_hist) >= int(self.config.stoch_smooth_k):
            k = sum(self._raw_k_hist) / len(self._raw_k_hist)
            self._k_hist.append(k)
            if len(self._k_hist) >= int(self.config.stoch_smooth_d):
                d = sum(self._k_hist) / len(self._k_hist)

        bands = self._bands()
        if rsi is None or bands is None or k is None or d is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_rsi = rsi
            return None

        _, _, lower = bands
        prev_k = self._k_hist[-2] if len(self._k_hist) >= 2 else None
        stoch_cross_over_70 = prev_k is not None and k > float(self.config.stoch_exit_min) and prev_k <= float(
            self.config.stoch_exit_min
        )
        highs_rising = prev_high is not None and high > prev_high
        lows_rising = prev_low is not None and low > prev_low
        rsi_falling = prev_rsi is not None and rsi < prev_rsi
        divergence = highs_rising and lows_rising and rsi_falling

        entry_signal = (
            close < lower
            and k < float(self.config.stoch_entry_max)
            and k > d
            and rsi < float(self.config.rsi_entry_max)
        )
        partial_exit = stoch_cross_over_70 and divergence

        self._prev_high = high
        self._prev_low = low
        self._prev_rsi = rsi

        if not trade:
            return None
        return {"entry_signal": entry_signal, "partial_exit": partial_exit}

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_deviation) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _raw_stoch_k(self) -> float | None:
        length = int(self.config.stoch_length)
        if len(self._highs) < length or len(self._lows) < length:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            return 50.0
        return 100.0 * (self._closes[-1] - lowest) / (highest - lowest)

    def _partial_close(self, qty_percent: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_qty <= 0.0 or self.instrument is None:
            return
        pos = positions[0]
        remaining = abs(float(pos.quantity))
        raw = min(self._entry_qty * qty_percent / 100.0, remaining)
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, *, quantity=None) -> None:
        qty = quantity if quantity is not None else self._qty(price)
        if qty is None:
            return
        self._entry_qty = float(qty)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-stoch-rsi-partial-exit-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-rsi-partial-exit-long",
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
        self._rsi.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_k_hist.clear()
        self._k_hist.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_rsi = None
        self._entry_qty = 0.0
