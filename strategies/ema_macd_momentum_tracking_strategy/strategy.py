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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-macd-momentum-tracking-strategy"


def crossover_direction(
    *,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    previous_macd_line: float,
    previous_signal_line: float,
    macd_line: float,
    signal_line: float,
) -> str | None:
    """Return a direction only when both original crossovers occur on one bar."""
    ema_crossed_up = previous_fast_ema <= previous_slow_ema and fast_ema > slow_ema
    macd_crossed_up = previous_macd_line <= previous_signal_line and macd_line > signal_line
    if ema_crossed_up and macd_crossed_up:
        return "LONG"

    ema_crossed_down = previous_fast_ema >= previous_slow_ema and fast_ema < slow_ema
    macd_crossed_down = previous_macd_line >= previous_signal_line and macd_line < signal_line
    if ema_crossed_down and macd_crossed_down:
        return "SHORT"
    return None


def atr_exit_trigger(
    *,
    side: str,
    open_price: float,
    high_price: float,
    low_price: float,
    average_price: float,
    atr: float,
    multiplier: float,
) -> str | None:
    """Return the first ATR exit touched under TradingView's bar-path assumption."""
    if side == "LONG":
        stop_price = average_price - atr * multiplier
        take_profit_price = average_price + atr * multiplier * 2.0
        stop_touched = low_price <= stop_price
        take_profit_touched = high_price >= take_profit_price
    elif side == "SHORT":
        stop_price = average_price + atr * multiplier
        take_profit_price = average_price - atr * multiplier * 2.0
        stop_touched = high_price >= stop_price
        take_profit_touched = low_price <= take_profit_price
    else:
        raise ValueError("The side must be LONG or SHORT")

    if stop_touched and take_profit_touched:
        high_first = abs(high_price - open_price) <= abs(open_price - low_price)
        if side == "LONG":
            return "TAKE_PROFIT" if high_first else "STOP_LOSS"
        return "STOP_LOSS" if high_first else "TAKE_PROFIT"
    if stop_touched:
        return "STOP_LOSS"
    if take_profit_touched:
        return "TAKE_PROFIT"
    return None


class _Macd:
    """Maintain the Pine-style MACD line and its EMA signal line."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return self.signal.value

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class _PineAtr:
    """Reproduce Pine ta.atr using true range and Wilder's moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value = 0.0
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            true_range = high - low
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close

        if not self.initialized:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
                self.initialized = True
            return
        self.value = ((self.period - 1) * self.value + true_range) / self.period

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = 0.0
        self.initialized = False


class EmaMacdMomentumTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily EMA and MACD momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    slow_ema_period: PositiveInt = 21
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767
    warmup_days: PositiveInt = 30


class EmaMacdMomentumTracking(Strategy):
    """Migrate FMZ 468319 without changing its signal or risk direction.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders
    (the legacy single netting order of quantity + position is not used). The
    ATR stop/take-profit is anchored to the actual average fill; a hit cancels
    orders and latches reduce-only closes until actually flat. A position whose
    ATR stop cannot be derived (e.g. after a restart before ATR is warm) is
    closed through the same latch.
    """

    def __init__(self, config: EmaMacdMomentumTrackingConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("The fast EMA period must be less than the slow EMA period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("The MACD fast period must be less than the slow period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.macd = _Macd(
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self.atr = _PineAtr(config.atr_period)
        self._previous_values: tuple[float, float, float, float] | None = None
        self._last_position_side: str | None = None
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self._entry_grace = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        active_atr = self.atr.value if self.atr.initialized else None
        self._update_state(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        # The source skips the ATR exit on the first bar after an entry it placed;
        # a position found without that entry (restart) is checked immediately.
        entry_grace = self._entry_grace
        self._entry_grace = False
        current_side = self._position_side()
        position = self._open_position()
        if self._exit_pending:
            self._run_exit_latch(current_side)
            self._last_position_side = current_side
            return
        if position is not None and (
            current_side == self._last_position_side or not entry_grace
        ):
            if active_atr is None:
                # No derivable ATR stop for an open position: fail closed.
                self._run_exit_latch(current_side)
                self._last_position_side = current_side
                return
            exit_trigger = atr_exit_trigger(
                side=current_side,
                open_price=bar.open.as_double(),
                high_price=bar.high.as_double(),
                low_price=bar.low.as_double(),
                average_price=float(position.avg_px_open),
                atr=active_atr,
                multiplier=self.config.atr_multiplier,
            )
            if exit_trigger is not None:
                self._run_exit_latch(current_side)
                self._last_position_side = current_side
                return

        if not self._ready() or self._has_pending_orders():
            self._last_position_side = current_side
            return

        direction = self._signal_direction()
        close = bar.close.as_double()
        if direction == "LONG" and current_side != "LONG":
            self._stage(OrderSide.BUY, close, current_side == "SHORT")
        elif direction == "SHORT" and current_side != "SHORT":
            self._stage(OrderSide.SELL, close, current_side == "LONG")
        self._last_position_side = current_side

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._pending_reversal = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        else:
            self._enter(side, price)

    def _update_state(self, bar: Bar) -> None:
        self._previous_values = (
            self.fast_ema.value,
            self.slow_ema.value,
            self.macd.line,
            self.macd.signal_line,
        )
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.macd.update_raw(close)
        self.atr.update(bar.high.as_double(), bar.low.as_double(), close)

    def _ready(self) -> bool:
        return (
            self._previous_values is not None
            and self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.macd.initialized
            and self.atr.initialized
        )

    def _signal_direction(self) -> str | None:
        assert self._previous_values is not None
        previous_fast, previous_slow, previous_macd, previous_signal = self._previous_values
        return crossover_direction(
            previous_fast_ema=previous_fast,
            previous_slow_ema=previous_slow,
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            previous_macd_line=previous_macd,
            previous_signal_line=previous_signal,
            macd_line=self.macd.line,
            signal_line=self.macd.signal_line,
        )

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, current_side: str | None) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if current_side is not None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and self._open_position() is None and not self._has_pending_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_position() is not None or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    # --------------------------------------------------------------- openings

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_grace = True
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.macd.reset()
        self.atr.reset()
        self._previous_values = None
        self._last_position_side = None
        self._pending_reversal = None
        self._exit_pending = False
        self._entry_grace = False
