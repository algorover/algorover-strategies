from __future__ import annotations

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-ema-multi-period-dynamic-crossover-quantitative-trading-system"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def macd_position_signal(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    is_long: bool,
) -> str | None:
    """Return the FMZ long-only action for one completed bar."""
    if crossover(previous_macd, previous_signal, macd, signal) and not is_long:
        return "ENTER_LONG"
    if crossunder(previous_macd, previous_signal, macd, signal) and is_long:
        return "EXIT_LONG"
    return None


class _Macd:
    """Calculate the close-price MACD line and its exponential signal line."""

    def __init__(self, fast_length: int, slow_length: int, signal_smoothing: int) -> None:
        self.fast = ExponentialMovingAverage(fast_length)
        self.slow = ExponentialMovingAverage(slow_length)
        self.signal = ExponentialMovingAverage(signal_smoothing)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig(
    ManagedStrategyConfig,
    frozen=True,
    kw_only=True,
):
    """Configuration for the FMZ MACD crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    ema_10_length: PositiveInt = 10
    ema_20_length: PositiveInt = 20
    ema_50_length: PositiveInt = 50
    ema_100_length: PositiveInt = 100
    ema_200_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0122266
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.015


class MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystem(Strategy):
    """Bar-based migration of the long-only FMZ strategy 473132.

    Managed runtime: the long entry goes only through the shared capital-fraction
    decision with the Runtime exposure snapshot, only when flat with no pending
    orders. The MACD crossunder exit closes reduce-only. The added ``stop_loss_pct``
    loss exit (not in the source) closes reduce-only when a completed bar low breaches
    the percentage below the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending. A net position without a
    strategy position record, or any short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy fixed 1.0
    quantity mapped to order_fraction), stop_loss_pct loss exit and exit latch.
    """

    def __init__(
        self,
        config: MacdEmaMultiPeriodDynamicCrossoverQuantitativeTradingSystemConfig,
    ) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_smoothing)
        self.emas = (
            ExponentialMovingAverage(config.ema_10_length),
            ExponentialMovingAverage(config.ema_20_length),
            ExponentialMovingAverage(config.ema_50_length),
            ExponentialMovingAverage(config.ema_100_length),
            ExponentialMovingAverage(config.ema_200_length),
        )
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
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
        buy, sell = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: a short, a stop breach or an unrecorded position is closed.
        if self._exit_pending or is_short or (is_long and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        if is_long:
            if sell:
                self.close_all_positions(trade_id, reduce_only=True)
        elif buy:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _update(self, bar: Bar) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        self.macd.update_raw(close)
        for ema in self.emas:
            ema.update_raw(close)
        if not self.macd.initialized:
            return None
        macd = self.macd.line
        signal = self.macd.signal.value
        previous_macd = self.previous_macd
        previous_signal = self.previous_signal
        self.previous_macd = macd
        self.previous_signal = signal
        if previous_macd is None or previous_signal is None:
            return None
        return previous_macd, previous_signal, macd, signal

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        state = self._update(bar)
        if state is None:
            return False, False
        buy = macd_position_signal(*state, False) == "ENTER_LONG"
        sell = macd_position_signal(*state, True) == "EXIT_LONG"
        return buy, sell

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.macd.reset()
        for ema in self.emas:
            ema.reset()
        self.previous_macd = None
        self.previous_signal = None
        self._exit_pending = False
