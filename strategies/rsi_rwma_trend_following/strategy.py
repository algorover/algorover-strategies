from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-rwma-trend-following"


class RsiRwmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 20
    ma_type: str = "RWMA"
    ma_length: PositiveInt = 20
    rsi_long_threshold: PositiveFloat = 60.0
    rsi_short_threshold: PositiveFloat = 40.0
    roc_long_threshold: float = -1.0
    roc_short_threshold: float = 1.0
    take_profit_activation_atr: PositiveFloat = 5.0
    trailing_stop_pct: PositiveFloat = 3.0
    stop_loss_atr: PositiveFloat = 3.0
    atr_length: PositiveInt = 20
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 50_000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiRwmaTrendFollowing(Strategy):
    """Daily bidirectional RSI and retro-weighted MA trend strategy.

    This ports FMZ strategy 436501. A long signal requires RSI at or above 60
    and the 20-bar MA rate of change at or below -1 percent. A short signal is
    the mirror condition at RSI 40 and MA rate of change 1 percent. Each entry
    starts with a three-ATR stop. At five ATR of favorable movement, a trailing
    stop follows the bar extreme at three percent of the activation price.

    The source RWMA assigns one weight to the four newest observations and a
    second, 1.3-times-larger weight to every older observation. This preserves
    the executable Pine code rather than the differing prose description.

    The port compares the Nautilus RSI value (0-1 scale) with the 0-100 thresholds, so
    the long RSI test never passes and the short RSI test always does; this signal
    behaviour is kept unchanged (owner decision) and declared in the Manifest limitations.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source fixed-ratio money management (order cash
    adjusted from account balance) is replaced by ``order_fraction`` of
    ``initial_capital x leverage`` (the source initial cash fraction 0.95); the strategy
    never reads the account balance. An opposite signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders. After a restart, an open position without
    recorded stop state has its ATR stop and trailing activation rebuilt from the actual
    average entry price, or is closed when ATR or a strategy position record is missing.
    Stop and trailing exits latch (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replacing fixed-ratio
    sizing, close-then-open reversal, restart stop rebuild and exit latch.
    """

    def __init__(self, config: RsiRwmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.ma_type not in {"RWMA", "SMA"}:
            raise ValueError("ma_type must be RWMA or SMA")
        if config.rsi_short_threshold >= config.rsi_long_threshold:
            raise ValueError("rsi_short_threshold must be below rsi_long_threshold")
        if config.roc_long_threshold > 0 or config.roc_short_threshold < 0:
            raise ValueError("ROC thresholds must preserve the source signal direction")
        if config.stop_loss_atr < 0.1:
            raise ValueError("stop_loss_atr must be at least 0.1")
        if not 0.1 <= config.trailing_stop_pct < 100:
            raise ValueError("trailing_stop_pct must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._ma_values: deque[float] = deque(maxlen=int(config.ma_length) + 1)
        self._previous_close: float | None = None
        self._atr_value: float | None = None
        self._atr_seed: list[float] = []

        self._direction = 0
        self._stop_loss: float | None = None
        self._trail_activation: float | None = None
        self._trail_distance: float | None = None
        self._trailing_stop: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float, float] | None = None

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

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending:
            self._latch_exit(in_position)
        else:
            self._sync_position_state(is_long=is_long, in_position=in_position)
            if in_position and not self._exit_pending:
                self._manage_exit(bar)
        long_signal, short_signal = self._advance(bar, trade=True)
        if self._exit_pending or self._has_pending():
            return

        close = bar.close.as_double()
        atr = self._atr_value
        if atr is None:
            return
        if long_signal and self._direction != 1:
            self._flip_or_open(1, close, atr, opposite_open=is_short)
        elif short_signal and self._direction != -1:
            self._flip_or_open(-1, close, atr, opposite_open=is_long)

    def _flip_or_open(self, direction: int, price: float, atr: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._clear_position_state()
            self._deferred_entry = (direction, price, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(direction, price, atr)

    def _open(self, direction: int, price: float, atr: float) -> None:
        side = OrderSide.BUY if direction == 1 else OrderSide.SELL
        if self._enter(side, price):
            self._set_position_state(direction, price, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        direction, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(direction, price, atr)

    def _sync_position_state(self, *, is_long: bool, in_position: bool) -> None:
        """Rebuild stop state from the actual position after a restart, or clear stale state."""
        if not in_position:
            if self._direction != 0 and not self._has_pending():
                self._clear_position_state()
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        direction = 1 if is_long else -1
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._exit_position()
            return
        if self._direction == direction and self._stop_loss_state_known():
            return
        if self._atr_value is None:
            self._exit_position()
            return
        self._set_position_state(direction, entry, self._atr_value)

    def _stop_loss_state_known(self) -> bool:
        return self._stop_loss is not None or self._trail_distance is not None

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._update_atr(bar)
        self._closes.append(close)

        ma_value: float | None = None
        if len(self._closes) == int(self.config.ma_length):
            ma_value = self._moving_average(tuple(self._closes))
            self._ma_values.append(ma_value)

        if (
            not trade
            or ma_value is None
            or len(self._ma_values) <= int(self.config.ma_length)
            or not self._rsi.initialized
        ):
            return False, False

        old_ma = self._ma_values[0]
        if old_ma == 0:
            return False, False
        roc = (ma_value / old_ma - 1.0) * 100.0
        return self._signals(float(self._rsi.value), roc)

    def _moving_average(self, closes: tuple[float, ...]) -> float:
        if self.config.ma_type == "SMA":
            return sum(closes) / len(closes)
        length = len(closes)
        newest_first = tuple(reversed(closes))
        weight_x = 100.0 / (4.0 + (length - 4.0) * 1.30)
        weight_y = 1.30 * weight_x
        weights = tuple(weight_x if index <= 3 else weight_y for index in range(length))
        return sum(value * weight for value, weight in zip(newest_first, weights)) / sum(weights)

    def _signals(self, rsi: float, roc: float) -> tuple[bool, bool]:
        long_signal = (
            rsi >= float(self.config.rsi_long_threshold)
            and roc <= float(self.config.roc_long_threshold)
        )
        short_signal = (
            rsi <= float(self.config.rsi_short_threshold)
            and roc >= float(self.config.roc_short_threshold)
        )
        return long_signal, short_signal

    def _update_atr(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = bar.close.as_double()
        length = int(self.config.atr_length)
        if self._atr_value is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == length:
                self._atr_value = sum(self._atr_seed) / length
            return
        self._atr_value = (self._atr_value * (length - 1) + true_range) / length

    def _manage_exit(self, bar: Bar) -> None:
        # V3: once activated the trailing stop keeps protecting the position on later bars
        # (the earlier port returned before the trailing check after the activation bar).
        if self._direction == 0 or self._trail_distance is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._stop_loss is not None and self._trail_activation is not None:
            activated = False
            stopped = False
            if self._direction == 1:
                if high >= self._trail_activation:
                    activated = True
                elif low <= self._stop_loss:
                    stopped = True
            else:
                if low <= self._trail_activation:
                    activated = True
                elif high >= self._stop_loss:
                    stopped = True

            if stopped:
                self._exit_position()
                return
            if activated:
                self._stop_loss = None
                self._trail_activation = None

        if self._trail_activation is not None or self._trail_distance is None:
            return
        if self._direction == 1:
            candidate = high - self._trail_distance
            self._trailing_stop = max(candidate, self._trailing_stop or candidate)
            if low <= self._trailing_stop:
                self._exit_position()
        else:
            candidate = low + self._trail_distance
            self._trailing_stop = min(candidate, self._trailing_stop or candidate)
            if high >= self._trailing_stop:
                self._exit_position()

    def _set_position_state(self, direction: int, close: float, atr: float) -> None:
        self._direction = direction
        activation_delta = float(self.config.take_profit_activation_atr) * atr
        self._trail_activation = close + direction * activation_delta
        self._stop_loss = close - direction * float(self.config.stop_loss_atr) * atr
        self._trail_distance = self._trail_activation * float(self.config.trailing_stop_pct) / 100.0
        self._trailing_stop = None

    def _clear_position_state(self) -> None:
        self._direction = 0
        self._stop_loss = None
        self._trail_activation = None
        self._trail_distance = None
        self._trailing_stop = None

    def _exit_position(self) -> None:
        self._clear_position_state()
        self._latch_exit(True)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._closes.clear()
        self._ma_values.clear()
        self._previous_close = None
        self._atr_value = None
        self._atr_seed.clear()
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_position_state()
