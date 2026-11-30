from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollingerBandsStochasticRsiExtremeStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source strategy's close-based 15-minute signals."""

    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_length: PositiveInt = 20
    bollinger_multiplier: PositiveFloat = 2.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    upper_limit: PositiveFloat = 90.0
    lower_limit: PositiveFloat = 10.0
    trade_size: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_total_exposure_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 672
    warmup_days: PositiveInt = 1


class _PineStochasticRsi:
    """Calculate Wilder RSI followed by Pine-style stochastic smoothing."""

    def __init__(self, rsi_length: int, stochastic_length: int, smooth_k: int, smooth_d: int) -> None:
        self.rsi_length = rsi_length
        self.stochastic_length = stochastic_length
        self.smooth_k = smooth_k
        self.smooth_d = smooth_d
        self.reset()

    def reset(self) -> None:
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_values: deque[float] = deque(maxlen=self.stochastic_length)
        self._stochastic_values: deque[float] = deque(maxlen=self.smooth_k)
        self._k_values: deque[float] = deque(maxlen=self.smooth_d)

    def update(self, close: float) -> tuple[float, float] | None:
        """Return the current smoothed K and D pair once both are ready."""
        rsi = self._update_rsi(close)
        if rsi is None:
            return None

        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.stochastic_length:
            return None

        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        denominator = highest - lowest
        stochastic = 0.0 if denominator == 0.0 else 100.0 * (rsi - lowest) / denominator
        self._stochastic_values.append(stochastic)
        if len(self._stochastic_values) < self.smooth_k:
            return None

        k = sum(self._stochastic_values) / self.smooth_k
        self._k_values.append(k)
        if len(self._k_values) < self.smooth_d:
            return None
        return k, sum(self._k_values) / self.smooth_d

    def _update_rsi(self, close: float) -> float | None:
        """Return Wilder RSI after seeding its recursive moving averages."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.rsi_length:
                return None
            self._average_gain = sum(self._seed_gains) / self.rsi_length
            self._average_loss = sum(self._seed_losses) / self.rsi_length
        else:
            weight = self.rsi_length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.rsi_length
            self._average_loss = (self._average_loss * weight + loss) / self.rsi_length

        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class BollingerBandsStochasticRsiExtremeStrategy(Strategy):
    """Trade the source's deliberately inverted Bear and Bull entries."""

    def __init__(self, config: BollingerBandsStochasticRsiExtremeStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bollinger_length, config.bollinger_multiplier)
        self.stochastic_rsi = _PineStochasticRsi(
            config.rsi_length,
            config.stochastic_length,
            config.smooth_k,
            config.smooth_d,
        )
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous = self._previous_values()
        self._update_state(close)
        if previous is None or not self.bollinger.initialized:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        target_direction = self._signal_direction(
            previous_close=previous[0],
            close=close,
            previous_upper=previous[1],
            upper=self.bollinger.upper,
            previous_lower=previous[2],
            lower=self.bollinger.lower,
            previous_k=previous[3],
            previous_d=previous[4],
            upper_limit=self.config.upper_limit,
            lower_limit=self.config.lower_limit,
        )
        current_direction = self._current_direction()
        close = bar.close.as_double()
        if current_direction:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stop_pct = float(self.config.stop_loss_pct) / 100.0
                stopped = (current_direction > 0 and close <= entry * (1.0 - stop_pct)) or (
                    current_direction < 0 and close >= entry * (1.0 + stop_pct)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    self._pending_direction = 0
                    return
            if target_direction and target_direction != current_direction:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_direction = target_direction
                self._pending_size_multiplier = 2.0
                self._bars_in_position = 0
            return
        if self._pending_direction:
            target_direction = self._pending_direction
        if target_direction == 0:
            return
        size_multiplier = self._pending_size_multiplier if self._pending_direction else 1.0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0
        side = OrderSide.BUY if target_direction == 1 else OrderSide.SELL
        self._submit_market_order(side, close, size_multiplier)

    def _update_state(self, close: float) -> None:
        """Update both indicators and retain the current bar for the next signal."""
        self.bollinger.update_raw(close, close, close)
        oscillator = self.stochastic_rsi.update(close)
        if not self.bollinger.initialized or oscillator is None:
            return
        self._previous_close = close
        self._previous_upper = self.bollinger.upper
        self._previous_lower = self.bollinger.lower
        self._previous_k, self._previous_d = oscillator

    def _previous_values(self) -> tuple[float, float, float, float, float] | None:
        """Return the prior bar values needed by the two-bar signal."""
        values = (
            self._previous_close,
            self._previous_upper,
            self._previous_lower,
            self._previous_k,
            self._previous_d,
        )
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    @staticmethod
    def _signal_direction(
        *,
        previous_close: float,
        close: float,
        previous_upper: float,
        upper: float,
        previous_lower: float,
        lower: float,
        previous_k: float,
        previous_d: float,
        upper_limit: float,
        lower_limit: float,
    ) -> int:
        """Return 1 for the source Bear entry, -1 for Bull, or 0 for no entry."""
        bear = (
            previous_close > previous_upper
            and close < upper
            and previous_k > upper_limit
            and previous_d > upper_limit
        )
        if bear:
            return 1
        bull = (
            previous_close < previous_lower
            and close > lower
            and previous_k < lower_limit
            and previous_d < lower_limit
        )
        if bull:
            return -1
        return 0

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_market_order(self, side: OrderSide, price: float, size_multiplier: float) -> None:
        """Submit a fixed-size entry or a same-size position reversal."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction) * float(self.config.trade_size) * size_multiplier,
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-stochastic-rsi-extreme", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-stochastic-rsi-extreme",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.stochastic_rsi.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_k = None
        self._previous_d = None
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0
