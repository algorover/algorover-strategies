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
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-pivot-elastic-stop"


class StochPivotElasticStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Stochastic cross entries with confirmed-pivot elastic stops."""

    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 13
    period_d: PositiveInt = 3
    slowing: PositiveInt = 4
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    take_profit_pct: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochPivotElasticStop(Strategy):
    """Port of the FMZ stochastic elastic-stop Pine strategy.

    K/D smoothing and one-left/one-right confirmed pivots match Pine. Because
    the framework does not conveniently reproduce its offset stop-entry and
    cancellation workflow, signals enter at the signal-bar close. The source's
    400-tick target is deliberately replaced by a configurable entry-price
    ``take_profit_pct`` target (preset 1.5%); pivot stops retain source behavior.

    2026-08-12: while already long/short, a fresh GoLong/GoShort now refreshes
    the elastic pivot stop (Pine reassigns ``stoploss_*`` on every signal bar).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Pivot-stop and target exits now cancel open orders and latch reduce-only closes until
    flat with nothing pending. Because a refreshed pivot stop can move away from the
    entry, V3 adds a ``stop_loss_pct`` backstop (not in the source) from the actual
    average entry (``avg_px_open``) on completed bars. A position without recorded pivot
    stop state (for example after a restart) or without a strategy record is closed,
    because the pivot stop is a bar level, not a preset distance. A reversal closes
    first and opens only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: StochPivotElasticStopConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self.stoch = Stochastics(
            config.period_k,
            config.period_d,
            config.slowing,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._last_pivot_high: float | None = None
        self._last_pivot_low: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        prev_k = self.stoch.value_k if self.stoch.initialized else None
        prev_d = self.stoch.value_d if self.stoch.initialized else None
        self._update(bar)
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # No recorded pivot stop (e.g. restart) -> close rather than hold unprotected.
        risk_exit = in_position and (
            self._stop_price <= 0.0 or self._loss_hit(high, low, is_long=is_long)
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._entry_price = self._stop_price = 0.0
        if prev_k is None or prev_d is None or not self.stoch.initialized or self._has_pending():
            return
        k, d = self.stoch.value_k, self.stoch.value_d
        go_long = prev_k <= prev_d and k > d and k < float(self.config.overbought)
        go_short = prev_k >= prev_d and k < d and k > float(self.config.oversold)

        # Pine refreshes stoploss_long/short on every GoLong/GoShort, even while already
        # in that direction; only the stop entry path is omitted (market-on-close substitute).
        if go_long and self.config.allow_long:
            stop = min(low, self._last_pivot_low or low)
            if not is_long:
                self._stage(OrderSide.BUY, close, stop)
                return
            self._stop_price = stop
        elif go_short and self.config.allow_short:
            stop = max(high, self._last_pivot_high or high)
            if not is_short:
                self._stage(OrderSide.SELL, close, stop)
                return
            self._stop_price = stop

        if is_long or is_short:
            entry = self._average_entry() or self._entry_price
            target = float(self.config.take_profit_pct) / 100.0
            if is_long:
                exit_now = low <= self._stop_price or high >= entry * (1.0 + target)
            else:
                exit_now = high >= self._stop_price or low <= entry * (1.0 - target)
            if exit_now:
                self._latch_exit(True)
                self._entry_price = self._stop_price = 0.0

    def _update(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.stoch.update_raw(high, low, bar.close.as_double())
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == 3:
            left, middle, right = self._highs
            if left < middle > right:
                self._last_pivot_high = middle
        if len(self._lows) == 3:
            left, middle, right = self._lows
            if left > middle < right:
                self._last_pivot_low = middle

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _enter(self, side: OrderSide, price: float, stop: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        self._entry_price = price
        self._stop_price = stop
        return True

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.stoch.reset()
        self._highs.clear()
        self._lows.clear()
        self._last_pivot_high = self._last_pivot_low = None
        self._entry_price = self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
