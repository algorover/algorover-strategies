from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRma:
    """Calculate Pine Script's RMA after a full simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        """Add one observation and return the initialized RMA when available."""
        if value is None:
            return None
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class PineEma:
    """Calculate Pine Script's EMA with a simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        """Return the current EMA after its source window is initialized."""
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class PineAdx:
    """Reproduce the source's Wilder-smoothed directional movement and ADX."""

    def __init__(self, period: int) -> None:
        self.true_range = WilderRma(period)
        self.plus_movement = WilderRma(period)
        self.minus_movement = WilderRma(period)
        self.adx = WilderRma(period)
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None
        self.last_plus: float | None = None
        self.last_minus: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        """Return ADX after all source RMA stages are initialized."""
        if self.previous_close is None:
            true_range = high - low
            plus_dm = None
            minus_dm = None
        else:
            true_range = max(high - low, abs(high - self.previous_close), abs(low - self.previous_close))
            upward = high - self.previous_high  # type: ignore[operator]
            downward = self.previous_low - low  # type: ignore[operator]
            plus_dm = upward if upward > downward and upward > 0.0 else 0.0
            minus_dm = downward if downward > upward and downward > 0.0 else 0.0

        smoothed_range = self.true_range.update(true_range)
        smoothed_plus = self.plus_movement.update(plus_dm)
        smoothed_minus = self.minus_movement.update(minus_dm)
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close
        if smoothed_range is None or smoothed_plus is None or smoothed_minus is None:
            return None
        if smoothed_range != 0.0:
            self.last_plus = 100.0 * smoothed_plus / smoothed_range
            self.last_minus = 100.0 * smoothed_minus / smoothed_range
        if self.last_plus is None or self.last_minus is None:
            return None
        directional_sum = self.last_plus + self.last_minus
        dx = 100.0 * abs(self.last_plus - self.last_minus) / (directional_sum if directional_sum else 1.0)
        return self.adx.update(dx)


@dataclass(frozen=True)
class EntrySetup:
    """Describe one source stop entry and its fixed bracket prices."""

    side: str
    entry_price: float
    take_profit: float
    stop_loss: float


@dataclass(frozen=True)
class SignalResult:
    """Return one completed bar's cancellation flags and optional entry setup."""

    cancel_long: bool = False
    cancel_short: bool = False
    setup: EntrySetup | None = None


class SignalEngine:
    """Evaluate the source EMA, ADX, stop-entry, and bracket calculations."""

    def __init__(self, adx_period: int, adx_min: float, ema_length: int, high_period: int) -> None:
        self.ema = PineEma(ema_length)
        self.adx = PineAdx(adx_period)
        self.adx_min = adx_min
        self.high_period = high_period
        self.highs: deque[float] = deque(maxlen=high_period)
        self.lows: deque[float] = deque(maxlen=high_period)
        self.ema_history: deque[float] = deque(maxlen=high_period + 1)
        self.bars_since_low_above_ema: int | None = None
        self.bars_since_high_below_ema: int | None = None

    def update(self, high: float, low: float, close: float) -> SignalResult:
        """Return source-equivalent decisions calculated from one completed bar."""
        self.highs.append(high)
        self.lows.append(low)
        current_ema = self.ema.update(close)
        current_adx = self.adx.update(high, low, close)
        if current_ema is None:
            return SignalResult()

        self.ema_history.append(current_ema)
        if low >= current_ema:
            self.bars_since_low_above_ema = 0
        elif self.bars_since_low_above_ema is not None:
            self.bars_since_low_above_ema += 1
        if high <= current_ema:
            self.bars_since_high_below_ema = 0
        elif self.bars_since_high_below_ema is not None:
            self.bars_since_high_below_ema += 1

        if current_adx is None:
            return SignalResult()
        cancel_long = current_adx <= self.adx_min or high < current_ema
        cancel_short = current_adx <= self.adx_min or low > current_ema
        if len(self.highs) < self.high_period or len(self.ema_history) <= self.high_period:
            return SignalResult(cancel_long=cancel_long, cancel_short=cancel_short)

        prior_half_ema = self.ema_history[-1 - self.high_period // 2]
        prior_full_ema = self.ema_history[0]
        take_profit_long = max(self.highs)
        take_profit_short = min(self.lows)
        if (
            current_adx > self.adx_min
            and low < current_ema < high
            and current_ema > prior_half_ema
            and current_ema > prior_full_ema
            and take_profit_long > high
            and self.bars_since_low_above_ema is not None
        ):
            length = max(1, self.bars_since_low_above_ema)
            return SignalResult(
                cancel_long=cancel_long,
                cancel_short=cancel_short,
                setup=EntrySetup("LONG", high, take_profit_long, min(list(self.lows)[-length:])),
            )
        if (
            current_adx > self.adx_min
            and low < current_ema < high
            and current_ema < prior_half_ema
            and current_ema < prior_full_ema
            and take_profit_short < low
            and self.bars_since_high_below_ema is not None
        ):
            length = max(1, self.bars_since_high_below_ema)
            return SignalResult(
                cancel_long=cancel_long,
                cancel_short=cancel_short,
                setup=EntrySetup("SHORT", low, take_profit_short, max(list(self.highs)[-length:])),
            )
        return SignalResult(cancel_long=cancel_long, cancel_short=cancel_short)


class DualEmaCrossoverOscillationTrackingStrategyConfig(StrategyConfig, frozen=True):
    """Configuration preserving the representable defaults of FMZ strategy 437497."""

    instrument_id: InstrumentId
    bar_type: BarType
    adx_period: PositiveInt = 14
    adx_min: PositiveFloat = 30.0
    ema_length: PositiveInt = 20
    high_period: PositiveInt = 20
    allocation_pct: PositiveFloat = 100.0
    warmup_days: PositiveInt = 1


class DualEmaCrossoverOscillationTrackingStrategy(Strategy):
    """Five-minute migration of the source's bidirectional stop-entry strategy."""

    def __init__(self, config: DualEmaCrossoverOscillationTrackingStrategyConfig) -> None:
        super().__init__(config)
        if int(config.bar_type.spec.timedelta.total_seconds()) != 5 * 60:
            raise ValueError("bar_type must use the source five-minute timeframe")
        if config.allocation_pct > 100.0:
            raise ValueError("allocation_pct must not exceed 100")
        self.instrument: Instrument | None = None
        self.signals = self._new_signal_engine()
        self.long_entry_id: ClientOrderId | None = None
        self.short_entry_id: ClientOrderId | None = None
        self.exit_ids: set[ClientOrderId] = set()
        self.entry_setups: dict[ClientOrderId, EntrySetup] = {}

    def _new_signal_engine(self) -> SignalEngine:
        """Build an empty signal engine from the immutable strategy config."""
        return SignalEngine(
            adx_period=self.config.adx_period,
            adx_min=self.config.adx_min,
            ema_length=self.config.ema_length,
            high_period=self.config.high_period,
        )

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        result = self._update_signal(bar)
        if self.portfolio.is_flat(self.config.instrument_id):
            if result.cancel_long:
                self._cancel_entry("LONG")
            if result.cancel_short:
                self._cancel_entry("SHORT")
            if result.setup is not None:
                self._replace_entry(result.setup, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> SignalResult:
        """Update source calculations from one bar and return its decisions."""
        return self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _cancel_entry(self, side: str) -> None:
        """Cancel the active source-named entry for one direction."""
        client_order_id = self.long_entry_id if side == "LONG" else self.short_entry_id
        if client_order_id is None:
            return
        order = self.cache.order(client_order_id)
        if order is not None and order.is_open:
            self.cancel_order(order)

    def _replace_entry(self, setup: EntrySetup, close: float) -> None:
        """Replace one directional stop entry while the portfolio is flat."""
        assert self.instrument is not None
        self._cancel_entry(setup.side)
        quantity = self._entry_quantity(close)
        if quantity is None:
            return
        side = OrderSide.BUY if setup.side == "LONG" else OrderSide.SELL
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(setup.entry_price),
            reduce_only=False,
        )
        self.entry_setups[order.client_order_id] = setup
        if setup.side == "LONG":
            self.long_entry_id = order.client_order_id
        else:
            self.short_entry_id = order.client_order_id
        self.submit_order(order)

    def _entry_quantity(self, close: float):
        """Return source percent-of-equity quantity, or no quantity on failure."""
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        if account is None:
            self.log.error(f"Account unavailable: {self.config.instrument_id.venue}")
            return None
        balance = account.balance_total(self.instrument.quote_currency)
        if balance is None:
            self.log.error(f"Quote balance unavailable: {self.instrument.quote_currency}")
            return None
        raw_quantity = balance.as_double() * self.config.allocation_pct / 100.0 / close
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Quantity below instrument minimum: {raw_quantity}")
            return None

    def on_order_filled(self, event: OrderFilled) -> None:
        setup = self.entry_setups.pop(event.client_order_id, None)
        if setup is not None:
            self._submit_exits(setup, event.last_qty)
            other_side = "SHORT" if setup.side == "LONG" else "LONG"
            self._cancel_entry(other_side)
            return
        if event.client_order_id in self.exit_ids:
            self.exit_ids.discard(event.client_order_id)
            self._cancel_remaining_exits()

    def _submit_exits(self, setup: EntrySetup, quantity) -> None:
        """Submit the fixed source take-profit and stop-loss after entry fills."""
        assert self.instrument is not None
        side = OrderSide.SELL if setup.side == "LONG" else OrderSide.BUY
        take_profit = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(setup.take_profit),
            reduce_only=True,
        )
        stop_loss = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(setup.stop_loss),
            reduce_only=True,
        )
        self.exit_ids.update((take_profit.client_order_id, stop_loss.client_order_id))
        self.submit_order(take_profit)
        self.submit_order(stop_loss)

    def _cancel_remaining_exits(self) -> None:
        """Cancel the sibling exit to reproduce the source bracket lifecycle."""
        for client_order_id in tuple(self.exit_ids):
            order = self.cache.order(client_order_id)
            if order is not None and order.is_open:
                self.cancel_order(order)
        self.exit_ids.clear()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals = self._new_signal_engine()
        self.long_entry_id = None
        self.short_entry_id = None
        self.exit_ids.clear()
        self.entry_setups.clear()
