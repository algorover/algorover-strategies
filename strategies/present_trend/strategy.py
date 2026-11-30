from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


PRICE_SOURCES = {"hlc3", "high", "low", "open", "hl2", "close", "hlcc4", "ohlc4"}
TRADE_DIRECTIONS = {"Long", "Short", "Both"}


def select_price_source(
    source: str,
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
) -> float:
    """Return the Pine-compatible selected price for one completed bar."""
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "open":
        return open_price
    if source == "hl2":
        return (high + low) / 2.0
    if source == "close":
        return close
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    raise ValueError(f"Unsupported price_source: {source}")


def position_action(
    direction: str,
    trade_direction: str,
    *,
    is_long: bool,
    is_short: bool,
) -> str | None:
    """Map a confirmed trend and position to the source lifecycle action."""
    if trade_direction == "Both":
        if direction == "BUY" and not is_long:
            return "REVERSE_LONG" if is_short else "ENTER_LONG"
        if direction == "SELL" and not is_short:
            return "REVERSE_SHORT" if is_long else "ENTER_SHORT"
    elif trade_direction == "Long":
        if direction == "BUY" and not is_long:
            return "ENTER_LONG"
        if direction == "SELL" and is_long:
            return "CLOSE_LONG"
    elif trade_direction == "Short":
        if direction == "SELL" and not is_short:
            return "ENTER_SHORT"
        if direction == "BUY" and is_short:
            return "CLOSE_SHORT"
    return None


class PresentTrendState:
    """Calculate PresentTrend and return confirmed trend changes.

    ``update`` returns ``"BUY"``, ``"SELL"``, or ``None``. Crosses use the
    value from two completed bars earlier, and the bar-count confirmation
    mirrors the source ``barssince`` expressions.
    """

    def __init__(self, length: int, multiplier: float, use_rsi: bool) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if multiplier <= 0.0:
            raise ValueError("multiplier must be positive")
        self.length = length
        self.multiplier = multiplier
        self.use_rsi = use_rsi
        self._true_ranges: deque[float] = deque(maxlen=length)
        self._positive_flows: deque[float] = deque(maxlen=length)
        self._negative_flows: deque[float] = deque(maxlen=length)
        self._trend_values: deque[float] = deque(maxlen=4)
        self._previous_close: float | None = None
        self._previous_typical: float | None = None
        self._previous_rsi_source: float | None = None
        self._rsi_gain: float | None = None
        self._rsi_loss: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._bar_index = -1
        self._last_buy_index: int | None = None
        self._last_sell_index: int | None = None

    @property
    def initialized(self) -> bool:
        """Return whether ATR and the selected momentum calculation are ready."""
        momentum_ready = self._rsi_gain is not None if self.use_rsi else len(self._positive_flows) == self.length
        return len(self._true_ranges) == self.length and momentum_ready

    @property
    def value(self) -> float | None:
        """Return the most recent PresentTrend value when available."""
        return self._trend_values[-1] if self._trend_values else None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        volume: float,
        rsi_source: float,
    ) -> str | None:
        """Consume one completed bar and return its confirmed direction change."""
        values = (high, low, close, volume, rsi_source)
        if not all(isfinite(value) for value in values) or high < low or volume < 0.0:
            raise ValueError("bar values must be finite and internally consistent")

        self._bar_index += 1
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._true_ranges.append(true_range)

        typical = (high + low + close) / 3.0
        raw_flow = typical * volume
        if self._previous_typical is None or typical == self._previous_typical:
            positive_flow = 0.0
            negative_flow = 0.0
        elif typical > self._previous_typical:
            positive_flow = raw_flow
            negative_flow = 0.0
        else:
            positive_flow = 0.0
            negative_flow = raw_flow
        self._positive_flows.append(positive_flow)
        self._negative_flows.append(negative_flow)
        self._update_rsi(rsi_source)
        self._previous_close = close
        self._previous_typical = typical

        if not self.initialized:
            return None

        atr = sum(self._true_ranges) / self.length
        upper_threshold = low - atr * self.multiplier
        lower_threshold = high + atr * self.multiplier
        previous_trend = self._trend_values[-1] if self._trend_values else 0.0
        momentum = self._rsi_value() if self.use_rsi else self._mfi_value()
        trend = max(previous_trend, upper_threshold) if momentum >= 50.0 else min(previous_trend, lower_threshold)

        buy_cross = False
        sell_cross = False
        if len(self._trend_values) >= 3:
            two_bars_ago = self._trend_values[-2]
            three_bars_ago = self._trend_values[-3]
            buy_cross = trend > two_bars_ago and previous_trend <= three_bars_ago
            sell_cross = trend < two_bars_ago and previous_trend >= three_bars_ago

        signal = self._confirmed_signal(buy_cross=buy_cross, sell_cross=sell_cross)
        self._trend_values.append(trend)
        return signal

    def reset(self) -> None:
        """Reset all rolling calculations and signal history."""
        self.__init__(self.length, self.multiplier, self.use_rsi)

    def _update_rsi(self, source: float) -> None:
        if self._previous_rsi_source is None:
            self._previous_rsi_source = source
            return
        change = source - self._previous_rsi_source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._previous_rsi_source = source
        if self._rsi_gain is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) == self.length:
                self._rsi_gain = sum(self._rsi_seed_gains) / self.length
                self._rsi_loss = sum(self._rsi_seed_losses) / self.length
            return
        smoothing = self.length - 1
        self._rsi_gain = (self._rsi_gain * smoothing + gain) / self.length
        assert self._rsi_loss is not None
        self._rsi_loss = (self._rsi_loss * smoothing + loss) / self.length

    def _rsi_value(self) -> float:
        assert self._rsi_gain is not None
        assert self._rsi_loss is not None
        if self._rsi_loss == 0.0:
            return 100.0 if self._rsi_gain > 0.0 else 50.0
        relative_strength = self._rsi_gain / self._rsi_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _mfi_value(self) -> float:
        positive = sum(self._positive_flows)
        negative = sum(self._negative_flows)
        if negative == 0.0:
            return 100.0 if positive > 0.0 else 50.0
        ratio = positive / negative
        return 100.0 - 100.0 / (1.0 + ratio)

    def _confirmed_signal(self, *, buy_cross: bool, sell_cross: bool) -> str | None:
        signal = None
        if buy_cross:
            if self._last_buy_index is not None and self._last_sell_index is not None:
                previous_buy_distance = self._bar_index - self._last_buy_index - 1
                sell_distance = self._bar_index - self._last_sell_index
                if previous_buy_distance > sell_distance:
                    signal = "BUY"
            self._last_buy_index = self._bar_index
        elif sell_cross:
            if self._last_sell_index is not None and self._last_buy_index is not None:
                previous_sell_distance = self._bar_index - self._last_sell_index - 1
                buy_distance = self._bar_index - self._last_buy_index
                if previous_sell_distance > buy_distance:
                    signal = "SELL"
            self._last_sell_index = self._bar_index
        return signal


STRATEGY_SLUG = "present-trend"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PresentTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ PresentTrend strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    price_source: str = "hlc3"
    length: PositiveInt = 14
    multiplier: PositiveFloat = 1.618
    use_rsi: bool = False
    trade_direction: str = "Both"
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class PresentTrend(Strategy):
    """Trade confirmed PresentTrend changes on completed source bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy 10% of free balance maps to ``order_fraction`` 0.1
    at leverage 1). A reversal closes the open position reduce-only first and defers the
    new entry until ``on_position_closed`` proves the account flat with no pending
    orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: PresentTrendConfig) -> None:
        super().__init__(config)
        if config.price_source not in PRICE_SOURCES:
            raise ValueError(f"Unsupported price_source: {config.price_source}")
        if config.trade_direction not in TRADE_DIRECTIONS:
            raise ValueError(f"Unsupported trade_direction: {config.trade_direction}")
        _validate_managed(config)
        required = config.bar_type.spec.timedelta * (config.length + 4)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.indicator = PresentTrendState(
            length=config.length,
            multiplier=float(config.multiplier),
            use_rsi=config.use_rsi,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        buy, sell = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not buy and not sell):
            return
        action = position_action(
            "BUY" if buy else "SELL",
            self.config.trade_direction,
            is_long=is_long,
            is_short=is_short,
        )
        if action in {"CLOSE_LONG", "CLOSE_SHORT"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action in {"REVERSE_LONG", "ENTER_LONG"}:
            side = OrderSide.BUY
        elif action in {"REVERSE_SHORT", "ENTER_SHORT"}:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        direction = self._update_indicator(bar)
        return direction == "BUY", direction == "SELL"

    def _update_indicator(self, bar: Bar) -> str | None:
        source = select_price_source(
            self.config.price_source,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        return self.indicator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            rsi_source=source,
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.indicator.reset()

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.indicator.reset()
