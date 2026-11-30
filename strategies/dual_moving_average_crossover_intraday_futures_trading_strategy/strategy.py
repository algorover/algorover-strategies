from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "dual-moving-average-crossover-intraday-futures-trading-strategy"


def _cross_direction(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> int:
    """Return 1 for crossover, -1 for crossunder, and 0 otherwise."""
    if fast > slow and previous_fast <= previous_slow:
        return 1
    if fast < slow and previous_fast >= previous_slow:
        return -1
    return 0


def _session_allows_entry(
    ts_event: int,
    start_hour: int,
    start_minute: int,
    end_hour: int,
    end_minute: int,
) -> bool:
    """Match the Pine v4 weekday session using the Binance UTC bar-open time."""
    bar_open = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    if bar_open.weekday() >= 5:
        return False
    minute = bar_open.hour * 60 + bar_open.minute
    start = start_hour * 60 + start_minute
    end = end_hour * 60 + end_minute
    return start <= minute < end


class _PineWma:
    """Calculate Pine WMA with linearly increasing weight toward the newest value."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self._weight_sum = period * (period + 1) / 2.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._period

    @property
    def value(self) -> float:
        return sum(
            weight * item
            for weight, item in enumerate(self._values, start=1)
        ) / self._weight_sum

    def update_raw(self, value: float) -> None:
        self._values.append(value)


class DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_wma_period: PositiveInt = 5
    slow_wma_period: PositiveInt = 20
    trend_wma_period: PositiveInt = 50
    session_start_hour: int = 9
    session_start_minute: int = 0
    session_end_hour: int = 14
    session_end_minute: int = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualMovingAverageCrossoverIntradayFuturesTradingStrategy(Strategy):
    """Trade WMA crossovers in the source session and reverse on opposite signals.

    The FMZ source computes ATR display bands but leaves every exit statement
    commented out. Positions therefore remain open until an eligible opposite
    crossover reverses them or the strategy stops.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). An opposite signal
    closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.
    """

    def __init__(
        self,
        config: DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if int(config.fast_wma_period) >= int(config.slow_wma_period):
            raise ValueError("fast_wma_period must be less than slow_wma_period")
        if int(config.slow_wma_period) >= int(config.trend_wma_period):
            raise ValueError("slow_wma_period must be less than trend_wma_period")
        self._validate_session(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_wma = _PineWma(int(config.fast_wma_period))
        self._slow_wma = _PineWma(int(config.slow_wma_period))
        self._trend_wma = _PineWma(int(config.trend_wma_period))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validate_session(
        config: DualMovingAverageCrossoverIntradayFuturesTradingStrategyConfig,
    ) -> None:
        values = (
            config.session_start_hour,
            config.session_start_minute,
            config.session_end_hour,
            config.session_end_minute,
        )
        start_hour, start_minute, end_hour, end_minute = (int(value) for value in values)
        if not 0 <= start_hour <= 23 or not 0 <= end_hour <= 23:
            raise ValueError("session hours must be between 0 and 23")
        if not 0 <= start_minute <= 59 or not 0 <= end_minute <= 59:
            raise ValueError("session minutes must be between 0 and 59")
        if start_hour * 60 + start_minute >= end_hour * 60 + end_minute:
            raise ValueError("session start must be before session end")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - self._warmup_delta()
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def _warmup_delta(self) -> timedelta:
        return timedelta(days=int(self.config.warmup_days))

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        signal = self._advance(bar)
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
            if self._latch_exit():
                return
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending_orders():
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        if self._has_pending_orders():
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

    def _advance(self, bar: Bar) -> int:
        close = bar.close.as_double()
        self._fast_wma.update_raw(close)
        self._slow_wma.update_raw(close)
        self._trend_wma.update_raw(close)
        if not (
            self._fast_wma.initialized
            and self._slow_wma.initialized
            and self._trend_wma.initialized
        ):
            return 0

        fast = float(self._fast_wma.value)
        slow = float(self._slow_wma.value)
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        self._previous_fast = fast
        self._previous_slow = slow
        if previous_fast is None or previous_slow is None:
            return 0
        if not _session_allows_entry(
            bar.ts_event,
            int(self.config.session_start_hour),
            int(self.config.session_start_minute),
            int(self.config.session_end_hour),
            int(self.config.session_end_minute),
        ):
            return 0

        cross = _cross_direction(previous_fast, previous_slow, fast, slow)
        trend = float(self._trend_wma.value)
        if cross > 0 and close > trend:
            return 1
        if cross < 0 and close < trend:
            return -1
        return 0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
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


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
