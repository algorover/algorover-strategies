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


STRATEGY_SLUG = "double-reversal-percentage-change-bar"


class DoubleReversalSignalState:
    """Preserve both stateful Pine signals and return their combined position target."""

    def __init__(
        self,
        *,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        use_price_change: bool,
        lookback: int,
        sell_zone: float,
        buy_zone: float,
        reverse: bool,
    ) -> None:
        if min(length, k_smoothing, d_length, lookback) <= 0:
            raise ValueError("lookback parameters must be positive")
        if not 0.0 < level <= 100.0:
            raise ValueError("level must be in the interval (0, 100]")
        if sell_zone >= buy_zone:
            raise ValueError("sell zone must be below buy zone")
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.use_price_change = use_price_change
        self.lookback = lookback
        self.sell_zone = sell_zone
        self.buy_zone = buy_zone
        self.reverse = reverse
        history_size = max(length, lookback + 1, 3)
        self.highs: deque[float] = deque(maxlen=history_size)
        self.lows: deque[float] = deque(maxlen=history_size)
        self.closes: deque[float] = deque(maxlen=history_size)
        self.raw_stochastics: deque[float] = deque(maxlen=k_smoothing)
        self.fast_stochastics: deque[float] = deque(maxlen=d_length)
        self.reversal_position = 0
        self.change_position = 0

    def update(self, *, high: float, low: float, close: float) -> int:
        """Add one closed bar and return -1, 0, or 1 as the source position target."""
        if low <= 0.0 or high < low or not low <= close <= high:
            raise ValueError("bar prices must be positive and ordered")
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)

        fast = self._update_fast_stochastic()
        slow = self._current_slow_stochastic(fast)
        if fast is not None and slow is not None and len(self.closes) >= 3:
            older, previous, current = tuple(self.closes)[-3:]
            if older < previous and current > previous and fast < slow and fast > self.level:
                self.reversal_position = 1
            elif older > previous and current < previous and fast > slow and fast < self.level:
                self.reversal_position = -1

        if len(self.closes) > self.lookback:
            earlier = self.closes[-self.lookback - 1]
            change = close - earlier
            if not self.use_price_change:
                change = change * 100.0 / earlier
            if change > self.buy_zone:
                self.change_position = 1
            elif change < self.sell_zone:
                self.change_position = -1

        target = 0
        if self.reversal_position == self.change_position and self.reversal_position != 0:
            target = self.reversal_position
        return -target if self.reverse else target

    def _update_fast_stochastic(self) -> float | None:
        if len(self.closes) < self.length:
            return None
        highest = max(tuple(self.highs)[-self.length :])
        lowest = min(tuple(self.lows)[-self.length :])
        raw = 0.0 if highest == lowest else 100.0 * (self.closes[-1] - lowest) / (highest - lowest)
        self.raw_stochastics.append(raw)
        if len(self.raw_stochastics) < self.k_smoothing:
            return None
        fast = sum(self.raw_stochastics) / self.k_smoothing
        self.fast_stochastics.append(fast)
        return fast

    def _current_slow_stochastic(self, fast: float | None) -> float | None:
        if fast is None or len(self.fast_stochastics) < self.d_length:
            return None
        return sum(self.fast_stochastics) / self.d_length

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.closes.clear()
        self.raw_stochastics.clear()
        self.fast_stochastics.clear()
        self.reversal_position = 0
        self.change_position = 0


class DoubleReversalPercentageChangeBarConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 434484 inputs and execution settings for one-hour source bars."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    use_price_change: bool = False
    lookback: PositiveInt = 1
    sell_zone: float = -0.33
    buy_zone: PositiveFloat = 0.33
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class DoubleReversalPercentageChangeBar(Strategy):
    """Run FMZ 434484 signals with Strategy Refactor V3 sizing and risk controls.

    The source fixed one-contract quantity is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source's single
    netting reversal order (twice the quantity) is replaced by a reduce-only close
    first; the new side opens only from ``on_position_closed`` once the account is
    flat with no pending orders. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending.
    """

    def __init__(self, config: DoubleReversalPercentageChangeBarConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = DoubleReversalSignalState(
            length=config.length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            level=config.level,
            use_price_change=config.use_price_change,
            lookback=config.lookback,
            sell_zone=config.sell_zone,
            buy_zone=config.buy_zone,
            reverse=config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        target = self.signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if target == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if (target == 1 and is_long) or (target == -1 and is_short):
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.signals.reset()
