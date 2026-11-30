from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-rsi-golden-cross-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class FibRsiGoldenCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    fast_length: PositiveInt = 50
    slow_length: PositiveInt = 200
    fib_lookback: PositiveInt = 50
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.42
    warmup_days: PositiveInt = 30


class FibRsiGoldenCrossFlip(Strategy):
    """SMA golden/death cross with Fibonacci 50% filter and RSI exits.

    FMZ index 3796 (Multi-Timeframe-Fibonacci-RSI-Golden-Cross-Trend-Following-
    Quantitative-Trading-Strategy.md). Long on ``goldenCross`` with ``close >
    fib50`` and ``rsi < 70``; short on ``deathCross`` with ``close < fib50`` and
    ``rsi > 30``. Close long when ``rsi > 70``; close short when ``rsi < 30``.
    Fib levels refresh when the 50-bar high/low changes. Source backtest
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL`` (title 15m ignored).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. An entry
    while a position is open (reversal or exit-then-entry on one bar) closes
    reduce-only first and opens only once flat with no working orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    signal bar breaches the percentage from the actual average fill, then latches
    (cancel open orders, keep closing) until flat with nothing pending. A net
    position without a strategy position record (e.g. after a restart) is closed.
    """

    def __init__(self, config: FibRsiGoldenCrossFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.fib_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._fib_high: float | None = None
        self._fib_low: float | None = None
        self._fib50: float | None = None
        self._prev_range_high: float | None = None
        self._prev_range_low: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        flags = self._advance(bar.close.as_double(), trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._run_exit_latch(in_position)
            return
        if flags is None or self._has_pending():
            return

        long_entry, short_entry, exit_long, exit_short = flags
        closing = False
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        elif is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if closing:
            # The exit close is already submitted; open once it has filled.
            self._pending_reversal = (side, close)
        elif in_position:
            self._reverse(side, close)
        else:
            self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._closes.append(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)

        if len(self._closes) == int(self.config.fib_lookback):
            range_high = max(self._closes)
            range_low = min(self._closes)
            if range_high != self._prev_range_high:
                self._fib_high = range_high
                self._prev_range_high = range_high
            if range_low != self._prev_range_low:
                self._fib_low = range_low
                self._prev_range_low = range_low
            if self._fib_high is not None and self._fib_low is not None:
                span = self._fib_high - self._fib_low
                self._fib50 = self._fib_high - span * 0.5

        if (
            not self._fast.initialized
            or not self._slow.initialized
            or not self._rsi.initialized
            or self._fib50 is None
            or prev_fast is None
            or prev_slow is None
        ):
            if self._fast.initialized and self._slow.initialized:
                self._prev_fast = float(self._fast.value)
                self._prev_slow = float(self._slow.value)
            return None

        fast_val = float(self._fast.value)
        slow_val = float(self._slow.value)
        rsi = float(self._rsi.value)
        fib50 = self._fib50
        golden = crossed_over(prev_fast, prev_slow, fast_val, slow_val)
        death = crossed_under(prev_fast, prev_slow, fast_val, slow_val)
        long_entry = golden and close > fib50 and rsi < float(self.config.rsi_overbought)
        short_entry = death and close < fib50 and rsi > float(self.config.rsi_oversold)
        exit_long = rsi > float(self.config.rsi_overbought)
        exit_short = rsi < float(self.config.rsi_oversold)
        self._prev_fast = fast_val
        self._prev_slow = slow_val
        if not trade:
            return None
        return long_entry, short_entry, exit_long, exit_short

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; fail closed without a position record."""
        entry = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        # Scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_reversal = None
        self._exit_pending = False
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._closes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._fib_high = None
        self._fib_low = None
        self._fib50 = None
        self._prev_range_high = None
        self._prev_range_low = None
