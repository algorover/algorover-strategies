from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineSupertrend:
    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction


_MA_PERIODS = (5, 10, 20, 30, 50, 100, 200)


class AlignedMaCumulativeHlSupertrendFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    include_partially_aligned: bool = True
    high_low_period: PositiveInt = 50
    lookback_period: PositiveInt = 10
    supertrend_mult: PositiveFloat = 2.0
    supertrend_length: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 210


class AlignedMaCumulativeHlSupertrendFlip(Strategy):
    """Aligned MA ladder + cumulative high/low index with SuperTrend entries.

    FMZ index 5693 (高低指标与均线配合指标策略). Executable Pine: long when
    SuperTrend dir == -1, rising aligned-MA index, rising cumulative HL index;
    short on the mirror; close long when dir == 1, close short when dir == -1.
    Default SMA ladder. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: AlignedMaCumulativeHlSupertrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mas = {period: SimpleMovingAverage(period) for period in _MA_PERIODS}
        hl_period = int(config.high_low_period)
        self._highs: deque[float] = deque(maxlen=hl_period)
        self._lows: deque[float] = deque(maxlen=hl_period)
        lookback = int(config.lookback_period)
        self._ma_alignment_hist: deque[float] = deque(maxlen=lookback)
        self._hl_index_hist: deque[float] = deque(maxlen=lookback)
        self._supertrend = _PineSupertrend(
            int(config.supertrend_length),
            float(config.supertrend_mult),
        )
        self._ma_alignment_direction = 0
        self._hl_direction = 0
        self._prev_aligned_index: float | None = None
        self._prev_cumulative_hl: float | None = None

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        direction = state["direction"]

        if is_long and direction == 1:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if is_short and direction == -1:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        if state["buy_entry"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif state["sell_entry"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _ma_alignment(self, close: float, ma_values: dict[int, float]) -> float:
        ma5, ma10, ma20, ma30, ma50, ma100, ma200 = (
            ma_values[5],
            ma_values[10],
            ma_values[20],
            ma_values[30],
            ma_values[50],
            ma_values[100],
            ma_values[200],
        )
        upward_score = 0
        upward_score += 1 if close > ma5 else 0
        upward_score += 1 if ma5 > ma10 else 0
        upward_score += 1 if ma10 > ma20 else 0
        upward_score += 1 if ma20 > ma30 else 0
        upward_score += 1 if ma30 > ma50 else 0
        upward_score += 1 if ma50 > ma100 else 0
        upward_score += 1 if ma100 > ma200 else 0

        upwards = (
            close > ma5
            and ma5 > ma10
            and ma10 > ma20
            and ma20 > ma30
            and ma30 > ma50
            and ma50 > ma100
            and ma100 > ma200
        )
        downwards = (
            close < ma5
            and ma5 < ma10
            and ma10 < ma20
            and ma20 < ma30
            and ma30 < ma50
            and ma50 < ma100
            and ma100 < ma200
        )
        if upwards:
            return 1.0
        if downwards:
            return -1.0
        if not self.config.include_partially_aligned:
            return 0.0
        if upward_score > 5:
            return 0.5
        if upward_score < 2:
            return -0.5
        if upward_score > 3:
            return 0.25
        return -0.25

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, int | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        ma_values: dict[int, float] = {}
        for period, sma in self._mas.items():
            sma.update_raw(close)
        for period, sma in self._mas.items():
            if not sma.initialized:
                return None
            ma_values[period] = float(sma.value)

        self._highs.append(high)
        self._lows.append(low)
        hl_period = int(self.config.high_low_period)
        if len(self._highs) < hl_period:
            return None

        current_high = max(self._highs) == high
        current_low = min(self._lows) == low
        high_low_value = 1.0 if current_high else -1.0 if current_low else 0.0

        ma_alignment = self._ma_alignment(close, ma_values)
        self._ma_alignment_hist.append(ma_alignment)
        self._hl_index_hist.append(high_low_value)
        lookback = int(self.config.lookback_period)
        if len(self._ma_alignment_hist) < lookback:
            return None

        aligned_index = sum(self._ma_alignment_hist)
        cumulative_hl = sum(self._hl_index_hist)

        if self._prev_aligned_index is not None:
            if aligned_index > self._prev_aligned_index:
                self._ma_alignment_direction = 1
            elif aligned_index < self._prev_aligned_index:
                self._ma_alignment_direction = -1
        self._prev_aligned_index = aligned_index

        if self._prev_cumulative_hl is not None:
            if cumulative_hl > self._prev_cumulative_hl:
                self._hl_direction = 1
            elif cumulative_hl < self._prev_cumulative_hl:
                self._hl_direction = -1
        self._prev_cumulative_hl = cumulative_hl

        direction = self._supertrend.update(high, low, close)
        if direction is None:
            return None

        buy_entry = direction == -1 and self._ma_alignment_direction == 1 and self._hl_direction == 1
        sell_entry = direction == 1 and self._ma_alignment_direction == -1 and self._hl_direction == -1

        if not trade:
            return None
        return {
            "direction": direction,
            "buy_entry": buy_entry,
            "sell_entry": sell_entry,
        }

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
            emit_order_sizing_rejection(strategy_slug="aligned_ma_cumulative_hl_supertrend_flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aligned_ma_cumulative_hl_supertrend_flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._ma_alignment_hist.clear()
        self._hl_index_hist.clear()
        self._ma_alignment_direction = 0
        self._hl_direction = 0
        self._prev_aligned_index = None
        self._prev_cumulative_hl = None
