from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-channel-trend"


class _SimpleMovingAverage:
    """Maintain a rolling simple moving average of close prices."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()


class _ExponentialMovingAverage:
    """Maintain an EMA using the recursive initialization used by Pine."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        alpha = 2.0 / (self.period + 1.0)
        self.value = value if self.value is None else alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class DualMovingAverageChannelTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_length: PositiveInt = 55
    long_ma_length: PositiveInt = 300
    ema1_length: PositiveInt = 576
    ema2_length: PositiveInt = 676
    initial_profit_level: PositiveFloat = 9.0
    trailing_stop_increment: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.643191
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.78


class DualMovingAverageChannelTrend(Strategy):
    """Trade the close-bar crossover rules from FMZ strategy 468338.

    The second EMA and two trailing-stop inputs are retained because they are
    source inputs, although the Pine order logic does not reference their
    values. Stop and target distances use the close of the latest short-SMA
    versus first-EMA crossover, exactly as the source does.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). An opposite entry
    signal closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    source distance stop only exists after a short-SMA/EMA crossover, so an
    added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageChannelTrendConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = _SimpleMovingAverage(int(config.short_ma_length))
        self._long_ma = _SimpleMovingAverage(int(config.long_ma_length))
        self._ema1 = _ExponentialMovingAverage(int(config.ema1_length))
        self._ema2 = _ExponentialMovingAverage(int(config.ema2_length))
        self._previous_values: tuple[float, float, float] | None = None
        self._distance_basis: float | None = None
        self._entry_close: float | None = None
        self._long_trail_activation: float | None = None
        self._short_trail_activation: float | None = None
        self._long_trail_high: float | None = None
        self._short_trail_low: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        signal = self._advance(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                self._clear_position_state()
                return
            is_long = is_short = False
        if signal is None or self._has_pending():
            return

        price_exit = self._price_exit(close, is_long=is_long, is_short=is_short)
        trailing_exit = self._trailing_exit(bar, is_long=is_long, is_short=is_short)
        if price_exit or trailing_exit:
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_position_state()
            return

        if signal["long_entry"]:
            self._signal_entry(OrderSide.BUY, close, is_long=is_long, is_short=is_short)
        elif signal["short_entry"]:
            self._signal_entry(OrderSide.SELL, close, is_long=is_long, is_short=is_short)

        self._schedule_trailing_exit(close, is_long=is_long, is_short=is_short)

    def _signal_entry(self, side: OrderSide, close: float, *, is_long: bool, is_short: bool) -> None:
        held, opposite = (is_long, is_short) if side == OrderSide.BUY else (is_short, is_long)
        if held:
            return
        if opposite:
            # Close the opposite side first; open only once actually flat.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_position_state()
            self._deferred_entry = (side, close)
            return
        self._entry_close = close
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._entry_close = price
        self._enter(side, price)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False


    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, close: float) -> dict[str, bool] | None:
        short_ma = self._short_ma.update(close)
        long_ma = self._long_ma.update(close)
        ema1 = self._ema1.update(close)
        self._ema2.update(close)
        if short_ma is None or long_ma is None:
            return None

        current = (short_ma, long_ma, ema1)
        previous = self._previous_values
        self._previous_values = current
        if previous is None:
            return None
        previous_short, previous_long, previous_ema1 = previous

        ema_cross_up = self._cross_over(short_ma + 5.0, ema1, previous_short + 5.0, previous_ema1)
        ma_cross_up = self._cross_over(short_ma + 5.0, long_ma, previous_short + 5.0, previous_long)
        ema_cross_down = self._cross_under(short_ma - 5.0, ema1, previous_short - 5.0, previous_ema1)
        ma_cross_down = self._cross_under(short_ma - 5.0, long_ma, previous_short - 5.0, previous_long)
        if ema_cross_up or ema_cross_down:
            self._distance_basis = close
        return {
            "long_entry": ema_cross_up or ma_cross_up,
            "short_entry": ema_cross_down or ma_cross_down,
            "ema_cross_up": ema_cross_up,
            "ema_cross_down": ema_cross_down,
        }

    @staticmethod
    def _cross_over(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
        return current_left > current_right and previous_left <= previous_right

    @staticmethod
    def _cross_under(current_left: float, current_right: float, previous_left: float, previous_right: float) -> bool:
        return current_left < current_right and previous_left >= previous_right

    def _price_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if self._distance_basis is None or self._entry_close is None:
            return False
        stop_distance = self._distance_basis / 70.0
        target_distance = self._distance_basis / 140.0
        if is_long:
            return close <= self._entry_close - stop_distance or close >= self._entry_close + target_distance
        if is_short:
            return close >= self._entry_close + stop_distance or close <= self._entry_close - target_distance
        return False

    def _schedule_trailing_exit(self, close: float, *, is_long: bool, is_short: bool) -> None:
        if self._distance_basis is None:
            return
        if is_long and close - self._distance_basis >= 150.0:
            self._long_trail_activation = close + 5.0
        if is_short and close - self._distance_basis <= -150.0:
            self._short_trail_activation = close - 5.0

    def _trailing_exit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self.instrument is None:
            return False
        offset = self.instrument.price_increment.as_double() * 5.0
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long and self._long_trail_activation is not None:
            if self._long_trail_high is None and high >= self._long_trail_activation:
                self._long_trail_high = high
            elif self._long_trail_high is not None:
                self._long_trail_high = max(self._long_trail_high, high)
            return self._long_trail_high is not None and low <= self._long_trail_high - offset
        if is_short and self._short_trail_activation is not None:
            if self._short_trail_low is None and low <= self._short_trail_activation:
                self._short_trail_low = low
            elif self._short_trail_low is not None:
                self._short_trail_low = min(self._short_trail_low, low)
            return self._short_trail_low is not None and high >= self._short_trail_low + offset
        return False

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            self._entry_close = None
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_position_state(self) -> None:
        self._entry_close = None
        self._long_trail_activation = None
        self._short_trail_activation = None
        self._long_trail_high = None
        self._short_trail_low = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ma.reset()
        self._long_ma.reset()
        self._ema1.reset()
        self._ema2.reset()
        self._previous_values = None
        self._distance_basis = None
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_position_state()
