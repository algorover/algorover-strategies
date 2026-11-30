from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-scalpeur-rsi-short"


class EmaScalpeurRsiShortStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the four-hour EMA and RSI short strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_fast_ema_period: PositiveInt = 9
    entry_slow_ema_period: PositiveInt = 26
    exit_first_ema_period: PositiveInt = 100
    exit_second_ema_period: PositiveInt = 55
    rsi_period: PositiveInt = 5
    rsi_threshold: PositiveFloat = 40.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 18
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaScalpeurRsiShortStrategy(Strategy):
    """Enter shorts on the source EMA crossunder and close on its exit crossover.

    Signals are evaluated from completed four-hour bars. The strategy keeps at
    most one net short position; the source has no stop-loss or take-profit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot, and only while flat with no pending orders. The source sizes
    with the whole account (``order_fraction`` 1.0 at leverage 1, envelope 1.0), so the
    current-equity cap rejects new shorts while equity is below initial_capital. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    high breaches the percentage above the actual average entry price, then latches (cancel
    open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: EmaScalpeurRsiShortStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.entry_fast_ema = ExponentialMovingAverage(config.entry_fast_ema_period)
        self.entry_slow_ema = ExponentialMovingAverage(config.entry_slow_ema_period)
        self.exit_first_ema = ExponentialMovingAverage(config.exit_first_ema_period)
        self.exit_second_ema = ExponentialMovingAverage(config.exit_second_ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._exit_pending = False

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_short, exit_short = self._advance(bar.close.as_double())
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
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

        if is_short and exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
        elif not in_position and enter_short:
            self._enter_short(bar.close.as_double())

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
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

    def _advance(self, close: float) -> tuple[bool, bool]:
        """Update indicators and return `(enter_short, exit_short)` signals."""
        previous_entry_fast = (
            self.entry_fast_ema.value if self.entry_fast_ema.initialized else None
        )
        previous_entry_slow = (
            self.entry_slow_ema.value if self.entry_slow_ema.initialized else None
        )
        previous_exit_first = (
            self.exit_first_ema.value if self.exit_first_ema.initialized else None
        )
        previous_exit_second = (
            self.exit_second_ema.value if self.exit_second_ema.initialized else None
        )

        self.entry_fast_ema.update_raw(close)
        self.entry_slow_ema.update_raw(close)
        self.exit_first_ema.update_raw(close)
        self.exit_second_ema.update_raw(close)
        self.rsi.update_raw(close)

        enter_short = False
        if (
            previous_entry_fast is not None
            and previous_entry_slow is not None
            and self.rsi.initialized
        ):
            crossed_under = (
                self.entry_fast_ema.value < self.entry_slow_ema.value
                and previous_entry_fast >= previous_entry_slow
            )
            # NautilusTrader exposes RSI on a 0..1 scale, while Pine uses 0..100.
            normalized_threshold = float(self.config.rsi_threshold) / 100.0
            enter_short = crossed_under and self.rsi.value > normalized_threshold

        exit_short = False
        if previous_exit_first is not None and previous_exit_second is not None:
            exit_short = (
                self.exit_first_ema.value > self.exit_second_ema.value
                and previous_exit_first <= previous_exit_second
            )
        return enter_short, exit_short

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_short(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.entry_fast_ema.reset()
        self.entry_slow_ema.reset()
        self.exit_first_ema.reset()
        self.exit_second_ema.reset()
        self.rsi.reset()
        self._exit_pending = False
