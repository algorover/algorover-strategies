from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _AtrTracker:
    def __init__(self, period: int) -> None:
        self.period = period
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period
        return self.atr

    def reset(self) -> None:
        self.true_ranges.clear()
        self.atr = None
        self.previous_close = None


class _PineSupertrend:
    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None
        self._prev_direction: int | None = None
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> int | None:
        middle = (high + low) / 2.0
        upper_band = middle + self.factor * atr
        lower_band = middle - self.factor * atr
        prior_close = self._previous_close
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend
        self._previous_close = close

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self._prev_direction = self.direction
        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction

    @property
    def prev_direction(self) -> int | None:
        return self._prev_direction

    def reset(self) -> None:
        self.upper_band = None
        self.lower_band = None
        self.supertrend = None
        self.direction = None
        self._prev_direction = None
        self._previous_close = None


class AtrClusterSupertrendBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 2
    supertrend_factor: PositiveFloat = 3.0
    training_data_period: PositiveInt = 17
    atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class AtrClusterSupertrendBracketFlip(Strategy):
    """ATR volatility cluster filtered SuperTrend with ATR brackets.

    FMZ index 4768 (Machine-Learning-Adaptive-SuperTrend-Quantitative-Trading-
    Strategy.md). Pine ``period: 10m`` remapped to ``1-HOUR-LAST-EXTERNAL``;
    lengths rescaled (atr 10→2, training 100→17). Long on bullish dir flip in
    low/medium volatility cluster with close above ST; short on bearish flip in
    high-vol cluster with close below ST. ATR-based stop/take-profit at entry.
    """

    def __init__(self, config: AtrClusterSupertrendBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.atr_length)
        train = int(config.training_data_period)
        self._atr = _AtrTracker(period)
        self._vol_history: deque[float] = deque(maxlen=train)
        self._supertrend = _PineSupertrend(float(config.supertrend_factor))
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        long_entry, short_entry = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if self._has_pending():
            return

        sl_dist = float(self.config.atr_multiplier) * self._current_atr()
        if sl_dist <= 0.0:
            return

        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_price = close - sl_dist
            self._take_profit_price = close + sl_dist * 1.5
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_price = close + sl_dist
            self._take_profit_price = close - sl_dist * 1.5

    def _current_atr(self) -> float:
        return self._atr.atr or 0.0

    def _cluster(self, volatility: float) -> int | None:
        if len(self._vol_history) < self._vol_history.maxlen:
            return None
        upper = max(self._vol_history)
        lower = min(self._vol_history)
        span = upper - lower
        high_vol = lower + span * 0.75
        medium_vol = lower + span * 0.5
        if volatility >= high_vol:
            return 0
        if volatility >= medium_vol:
            return 1
        return 2

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volatility = self._atr.update(high, low, close)
        if volatility is None:
            return None

        self._vol_history.append(volatility)
        cluster = self._cluster(volatility)
        direction = self._supertrend.update(high, low, close, volatility)
        prev_direction = self._supertrend.prev_direction
        st = self._supertrend.supertrend

        if cluster is None or direction is None or prev_direction is None or st is None:
            return None

        long_entry = short_entry = False
        if trade:
            bullish_flip = prev_direction >= 0 and direction < 0
            bearish_flip = prev_direction <= 0 and direction > 0
            long_entry = bullish_flip and cluster > 1 and close > st
            short_entry = bearish_flip and cluster == 0 and close < st

        if not trade:
            return None
        return long_entry, short_entry

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except (OrderSizingError, ValueError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug="atr-cluster-supertrend-bracket-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="atr-cluster-supertrend-bracket-flip", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id)

    def on_reset(self) -> None:
        self._atr.reset()
        self._vol_history.clear()
        self._supertrend.reset()
        self._clear_brackets()
