from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "multi-timeframe-rsi-moving-average"


class MultiTimeframeRsiMovingAverageConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    use_swing_exits: bool = True
    swing_lookback: PositiveInt = 20
    stop_loss_expander: PositiveFloat = 10.0
    take_profit_expander: PositiveFloat = 30.0
    reverse_trades: bool = False
    use_trailing_stop: bool = False
    rsi_source: str = "close"
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    wma_period: PositiveInt = 144
    sma_period: PositiveInt = 5
    atr_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class MultiTimeframeRsiMovingAverage(Strategy):
    """Stochastic RSI crosses filtered by hourly SMA and WMA direction.

    The FMZ declaration runs the Pine script on one-hour bars while its
    ``security(..., "60", ...)`` calls also request one-hour values. Therefore
    the chart and requested moving-average series are identical in the source
    run, despite the descriptive multi-timeframe label.

    Pine snapshots the swing and ATR values when a position first becomes
    visible. This implementation performs the same snapshot on the first bar
    that exposes the new net position. Exit levels remain fixed unless the
    source trailing-stop option is enabled.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot (the legacy
    100 USDT ``order_cash`` maps to ``order_fraction`` 0.001 of 100000 at leverage
    1). A flip closes the open position reduce-only first and opens the new side
    from ``on_position_closed`` once flat with no pending orders. Swing exits and an
    added always-on ``stop_loss_pct`` backstop from the actual average fill cancel
    open orders and latch reduce-only closing until flat (no entry on that path).
    Exit levels snapshot the actual ``avg_px_open``, so a restart rebuilds them
    from the open position; a net position without a strategy record is closed.
    """

    _VALID_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: MultiTimeframeRsiMovingAverageConfig) -> None:
        super().__init__(config)
        if config.rsi_source not in self._VALID_SOURCES:
            raise ValueError("rsi_source is not supported")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be below overbought_level")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_expander < 0.1:
            raise ValueError("stop_loss_expander must be at least 0.1")
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None
        self.instrument: Instrument | None = None
        history_size = max(config.wma_period, config.swing_lookback, config.atr_period) + 2
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=history_size)
        self._previous_source: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._rsi_values: deque[float] = deque(maxlen=config.stoch_period)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.smooth_d)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_period)
        self._atr: float | None = None
        self._position_direction = 0
        self._entry_price: float | None = None
        self._entry_extreme: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None
        self._pending_entry_price: float | None = None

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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def on_position_opened(self, event) -> None:
        price = getattr(event, "avg_px_open", None)
        if price is not None:
            self._entry_price = float(price)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        current = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous_k = self._k_values[-1] if self._k_values else None
        previous_d = self._current_d()
        self._update_indicators(current)
        current_k = self._k_values[-1] if self._k_values else None
        current_d = self._current_d()

        if not trade:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        position_changed = self._sync_position(current)
        in_position = self._position_direction != 0
        if self._exit_pending or (
            in_position
            and self._stop_hit(current[1], current[2], is_long=self._position_direction > 0)
        ):
            self._latch_exit(in_position)
            return
        if not position_changed and in_position and self._exit_triggered(current):
            self._latch_exit(True)
            return
        if (
            previous_k is None
            or previous_d is None
            or current_k is None
            or current_d is None
            or len(self._bars) < self.config.wma_period
        ):
            return
        closes = [item[3] for item in self._bars]
        sma = self._simple_average(closes[-self.config.sma_period :])
        wma = self._weighted_average(closes[-self.config.wma_period :])
        direction = self._signal_direction(
            previous_k=previous_k,
            previous_d=previous_d,
            current_k=current_k,
            current_d=current_d,
            sma=sma,
            wma=wma,
            oversold=self.config.oversold_level,
            overbought=self.config.overbought_level,
        )
        if self.config.reverse_trades:
            direction = -direction
        if direction != 0 and not self._has_pending():
            self._apply_signal(direction, current[3])

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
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

    def _update_indicators(self, current: tuple[float, float, float, float]) -> None:
        previous_close = self._bars[-1][3] if self._bars else None
        self._bars.append(current)
        true_range = current[1] - current[2]
        if previous_close is not None:
            true_range = max(
                true_range,
                abs(current[1] - previous_close),
                abs(current[2] - previous_close),
            )
        self._update_atr(true_range)

        source = self._source_value(current, self.config.rsi_source)
        if self._previous_source is None:
            self._previous_source = source
            return
        change = source - self._previous_source
        self._previous_source = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.config.rsi_period:
                return
            self._average_gain = sum(self._seed_gains) / self.config.rsi_period
            self._average_loss = sum(self._seed_losses) / self.config.rsi_period
        else:
            period = self.config.rsi_period
            self._average_gain = (self._average_gain * (period - 1) + gain) / period
            self._average_loss = (self._average_loss * (period - 1) + loss) / period
        if self._average_loss == 0.0:
            rsi = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            ratio = self._average_gain / self._average_loss
            rsi = 100.0 - 100.0 / (1.0 + ratio)
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self.config.stoch_period:
            return
        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        raw = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(self._simple_average(list(self._raw_stoch_values)))

    def _update_atr(self, true_range: float) -> None:
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == self.config.atr_period:
                self._atr = self._simple_average(list(self._true_ranges))
            return
        period = self.config.atr_period
        self._atr = (self._atr * (period - 1) + true_range) / period

    def _current_d(self) -> float | None:
        if len(self._k_values) < self.config.smooth_d:
            return None
        return self._simple_average(list(self._k_values))

    def _sync_position(self, current: tuple[float, float, float, float]) -> bool:
        direction = 1 if self.portfolio.is_net_long(self.config.instrument_id) else 0
        if self.portfolio.is_net_short(self.config.instrument_id):
            direction = -1
        if direction == self._position_direction:
            return False
        self._position_direction = direction
        if direction == 0:
            self._clear_exit_state()
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        actual = float(positions[0].avg_px_open) if positions else 0.0
        entry_price = (
            actual if actual > 0.0
            else self._entry_price or self._pending_entry_price or current[3]
        )
        self._entry_price = entry_price
        self._entry_extreme = current[1] if direction > 0 else current[2]
        self._set_exit_levels(direction, entry_price)
        self._pending_entry_price = None
        return True

    def _set_exit_levels(self, direction: int, entry_price: float) -> None:
        if self._atr is None or len(self._bars) < self.config.swing_lookback:
            self._stop_price = None
            self._take_profit_price = None
            return
        window = list(self._bars)[-self.config.swing_lookback :]
        swing_low = min(item[2] for item in window)
        swing_high = max(item[1] for item in window)
        atr_unit = self._atr / 5.0
        if direction > 0:
            self._stop_price = swing_low - atr_unit * self.config.stop_loss_expander
            self._take_profit_price = (
                entry_price + (entry_price - swing_low) + atr_unit * self.config.take_profit_expander
            )
        else:
            self._stop_price = swing_high + atr_unit * self.config.stop_loss_expander
            self._take_profit_price = (
                entry_price - (swing_high - entry_price) - atr_unit * self.config.take_profit_expander
            )

    def _exit_triggered(self, current: tuple[float, float, float, float]) -> bool:
        if not self.config.use_swing_exits:
            return False
        if self._stop_price is None or self._take_profit_price is None:
            return False
        if self.config.use_trailing_stop:
            self._update_trailing_stop(current)
        if self._position_direction > 0:
            return current[2] <= self._stop_price or current[1] >= self._take_profit_price
        return current[1] >= self._stop_price or current[2] <= self._take_profit_price

    def _update_trailing_stop(self, current: tuple[float, float, float, float]) -> None:
        assert self._entry_price is not None
        assert self._entry_extreme is not None
        assert self._stop_price is not None
        if self._position_direction > 0:
            entry_difference = self._entry_extreme - self._entry_price
            offset = self._entry_price - self._stop_price
            candidate = current[1] - offset - entry_difference
            self._stop_price = max(self._stop_price, candidate)
        else:
            entry_difference = self._entry_price - self._entry_extreme
            offset = self._stop_price - self._entry_price
            candidate = current[2] + offset + entry_difference
            self._stop_price = min(self._stop_price, candidate)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_signal(self, direction: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction > 0 and is_long) or (direction < 0 and is_short):
            return
        if is_long or is_short:
            # Close the open position first; open only once actually flat.
            self._deferred_entry = (direction, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(direction, price)

    def _open(self, direction: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._pending_entry_price = price
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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

    @staticmethod
    def _signal_direction(
        *,
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
        sma: float,
        wma: float,
        oversold: float,
        overbought: float,
    ) -> int:
        """Return the source direction: 1 for long, -1 for short, or 0."""
        cross_up = previous_k <= previous_d and current_k > current_d
        cross_down = previous_k >= previous_d and current_k < current_d
        if cross_up and current_k < oversold and sma > wma:
            return 1
        if cross_down and current_k > overbought and sma < wma:
            return -1
        return 0

    @staticmethod
    def _source_value(bar: tuple[float, float, float, float], source: str) -> float:
        open_price, high, low, close = bar
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + 2.0 * close) / 4.0
        if source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    @staticmethod
    def _simple_average(values: list[float]) -> float:
        return sum(values) / len(values)

    @staticmethod
    def _weighted_average(values: list[float]) -> float:
        denominator = len(values) * (len(values) + 1) / 2.0
        return sum((index + 1) * value for index, value in enumerate(values)) / denominator

    def _clear_exit_state(self) -> None:
        self._entry_price = None
        self._entry_extreme = None
        self._stop_price = None
        self._take_profit_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bars.clear()
        self._previous_source = None
        self._average_gain = None
        self._average_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._rsi_values.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._true_ranges.clear()
        self._atr = None
        self._position_direction = 0
        self._pending_entry_price = None
        self._clear_exit_state()
