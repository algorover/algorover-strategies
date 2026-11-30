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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrChannelStrategyConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 200
    channel_multiplier: PositiveInt = 4
    stop_loss_percent: PositiveFloat = 2.0
    warmup_days: PositiveInt = 34


class AtrChannelStrategy(Strategy):
    """Trade rolling breakouts with ATR-channel exits and fixed stops.

    The port preserves FMZ strategy 127691: entries use the current rolling
    high or low, while profitable exits require an excursion of
    ``channel_multiplier * stop_loss_percent`` percent before either a long
    lookback extreme or an ATR-channel re-entry can close the position.
    """

    def __init__(self, config: AtrChannelStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.atr_period) * int(config.channel_multiplier)
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=lookback)
        self._true_ranges: deque[float] = deque(maxlen=int(config.atr_period))
        self._closes: deque[float] = deque(maxlen=int(config.atr_period))
        self._previous_close: float | None = None
        self._held_direction = 0
        self._pending_entry_price: float | None = None
        self._queued_direction = 0
        self._entry_price: float | None = None
        self._highest_since_entry: float | None = None
        self._lowest_since_entry: float | None = None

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
        self._sync_position(bar)
        levels = self._advance(bar)
        if levels is None or self._has_pending():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._held_direction != 0:
            self._update_excursion(high, low)
            if self.should_exit(
                direction=self._held_direction,
                close=close,
                high=high,
                low=low,
                entry_price=self._entry_price,
                highest_since_entry=self._highest_since_entry,
                lowest_since_entry=self._lowest_since_entry,
                upper_band=levels[0],
                lower_band=levels[1],
                long_high=levels[4],
                long_low=levels[5],
                channel_multiplier=int(self.config.channel_multiplier),
                stop_loss_percent=float(self.config.stop_loss_percent),
            ):
                self._close_position()
                return

        direction = self.entry_direction(high, low, levels[2], levels[3])
        if self._held_direction == 0:
            direction = self._queued_direction or direction
            self._queued_direction = 0
            if direction != 0:
                self._enter(direction, close)
        elif direction == -self._held_direction:
            self._queued_direction = direction
            self._close_position()

    def _advance(
        self,
        bar: Bar,
    ) -> tuple[float, float, float, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(self._previous_close - high),
                abs(self._previous_close - low),
            )
        self._previous_close = close
        self._true_ranges.append(true_range)
        self._closes.append(close)
        self._bars.append((high, low, close))

        period = int(self.config.atr_period)
        long_lookback = period * int(self.config.channel_multiplier)
        if len(self._true_ranges) < period or len(self._bars) < period:
            return None
        atr = sum(self._true_ranges) / period
        center = sum(self._closes) / period
        recent = list(self._bars)[-period:]
        rolling_high = max(item[0] for item in recent)
        rolling_low = min(item[1] for item in recent)
        if len(self._bars) < long_lookback:
            long_high = float("inf")
            long_low = float("-inf")
        else:
            long_high = max(item[0] for item in self._bars)
            long_low = min(item[1] for item in self._bars)
        multiplier = int(self.config.channel_multiplier)
        return (
            center + multiplier * atr,
            center - multiplier * atr,
            rolling_high,
            rolling_low,
            long_high,
            long_low,
        )

    @staticmethod
    def entry_direction(high: float, low: float, rolling_high: float, rolling_low: float) -> int:
        """Return the FMZ breakout direction, preferring its first statement."""
        if high >= rolling_high:
            return 1
        if low <= rolling_low:
            return -1
        return 0

    @staticmethod
    def should_exit(
        *,
        direction: int,
        close: float,
        high: float,
        low: float,
        entry_price: float | None,
        highest_since_entry: float | None,
        lowest_since_entry: float | None,
        upper_band: float,
        lower_band: float,
        long_high: float,
        long_low: float,
        channel_multiplier: int,
        stop_loss_percent: float,
    ) -> bool:
        """Evaluate the source's profit activation and fixed-stop clauses."""
        if entry_price is None:
            return False
        stop_fraction = stop_loss_percent / 100.0
        activation = channel_multiplier * stop_fraction
        if direction > 0:
            fixed_stop = close <= entry_price * (1.0 - stop_fraction)
            profit_active = (
                highest_since_entry is not None
                and highest_since_entry >= entry_price * (1.0 + activation)
            )
            profit_exit = profit_active and (high >= long_high or close <= upper_band)
            return fixed_stop or profit_exit
        fixed_stop = close >= entry_price * (1.0 + stop_fraction)
        profit_active = (
            lowest_since_entry is not None
            and lowest_since_entry <= entry_price * (1.0 - activation)
        )
        profit_exit = profit_active and (low <= long_low or close >= lower_band)
        return fixed_stop or profit_exit

    def _sync_position(self, bar: Bar) -> None:
        actual = 0
        if self.portfolio.is_net_long(self.config.instrument_id):
            actual = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            actual = -1
        if actual == self._held_direction:
            return
        self._held_direction = actual
        if actual == 0:
            self._entry_price = None
            self._highest_since_entry = None
            self._lowest_since_entry = None
            return
        self._entry_price = self._pending_entry_price or bar.open.as_double()
        self._pending_entry_price = None
        self._highest_since_entry = bar.high.as_double()
        self._lowest_since_entry = bar.low.as_double()

    def _update_excursion(self, high: float, low: float) -> None:
        self._highest_since_entry = max(self._highest_since_entry or high, high)
        self._lowest_since_entry = min(self._lowest_since_entry or low, low)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, direction: int, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except (OrderSizingError, ValueError) as exc:
            if isinstance(exc, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug="atr-channel-strategy", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="atr-channel-strategy", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double()})
        self._pending_entry_price = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if direction > 0 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._true_ranges.clear()
        self._closes.clear()
        self._previous_close = None
        self._held_direction = 0
        self._pending_entry_price = None
        self._queued_direction = 0
        self._entry_price = None
        self._highest_since_entry = None
        self._lowest_since_entry = None
