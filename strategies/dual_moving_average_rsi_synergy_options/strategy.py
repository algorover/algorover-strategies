from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> int:
    """Return 1 for a long entry, -1 for a short entry, or 0 for no entry."""
    crossed_above = fast > slow and previous_fast <= previous_slow
    crossed_below = fast < slow and previous_fast >= previous_slow
    if crossed_above and rsi < rsi_oversold:
        return 1
    if crossed_below and rsi > rsi_overbought:
        return -1
    return 0


def source_exit_prices(
    average_entry_price: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return the source limit and stop prices, including its short-side formula."""
    if average_entry_price <= 0.0:
        raise ValueError("Average entry price must be positive")
    take_profit_price = average_entry_price * (1.0 + take_profit_pct / 100.0)
    stop_loss_price = average_entry_price * (1.0 - stop_loss_pct / 100.0)
    return take_profit_price, stop_loss_price


def source_exit_touched(
    is_long: bool,
    high: float,
    low: float,
    take_profit_price: float,
    stop_loss_price: float,
) -> bool:
    """Return whether the completed bar touches either source exit order."""
    if is_long:
        return high >= take_profit_price or low <= stop_loss_price

    # The Pine source intentionally applies the long-side formulas to shorts.
    # A short exit is a buy, so these order prices are normally marketable.
    return low <= take_profit_price or high >= stop_loss_price


STRATEGY_SLUG = "dual-moving-average-rsi-synergy-options"


class DualMovingAverageRsiSynergyOptionsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric inputs from FMZ strategy 477581."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 7
    slow_ma_period: PositiveInt = 13
    rsi_period: PositiveInt = 17
    rsi_overbought: float = 64.0
    rsi_oversold: float = 43.0
    take_profit_pct: PositiveFloat = 4.0
    stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DualMovingAverageRsiSynergyOptions(Strategy):
    """Trade completed-bar SMA crossovers confirmed by RSI on one linear perpetual.

    Despite the source name this is a single perpetual-futures market (no options or
    multi-leg orders). Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot; the legacy fixed 1 unit maps to
    ``order_fraction`` at the real median HYPEUSDT close. The source reversal (a 2-unit
    netting order) becomes a reduce-only close first, with the new 1-fraction entry
    deferred until ``on_position_closed`` proves the account flat with no pending orders.
    The source take-profit/stop exit (from the actual average entry price, with the
    source's long formulas applied to shorts), and a position without a strategy position
    record, cancel open orders and latch reduce-only closes until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(self, config: DualMovingAverageRsiSynergyOptionsConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("Fast MA period must be less than slow MA period")
        if not 50.0 <= config.rsi_overbought <= 100.0:
            raise ValueError("RSI overbought level must be between 50 and 100")
        if not 0.0 <= config.rsi_oversold <= 50.0:
            raise ValueError("RSI oversold level must be between 0 and 50")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.fast_ma = SimpleMovingAverage(config.fast_ma_period)
        self.slow_ma = SimpleMovingAverage(config.slow_ma_period)
        self.rsi = RelativeStrengthIndex(config.rsi_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.fast_ma.update_raw(close)
        self.slow_ma.update_raw(close)
        self.rsi.update_raw(close)
        if not self._indicators_ready():
            self._remember_averages()
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                self._remember_averages()
                return
            is_long = is_short = in_position = False

        assert self.previous_fast is not None
        assert self.previous_slow is not None
        signal = crossover_signal(
            self.previous_fast,
            self.previous_slow,
            self.fast_ma.value,
            self.slow_ma.value,
            self.rsi.value,
            self.config.rsi_overbought,
            self.config.rsi_oversold,
        )
        if signal != 0 and not self._has_pending_orders():
            self._submit_entry(signal, is_long, is_short, close)
        self._remember_averages()

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source take-profit/stop from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        take_profit_price, stop_loss_price = source_exit_prices(
            entry, self.config.take_profit_pct, self.config.stop_loss_pct,
        )
        return source_exit_touched(is_long, high, low, take_profit_price, stop_loss_price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_indicators(self, close: float) -> None:
        """Warm all indicators and retain the prior completed-bar averages."""
        self.fast_ma.update_raw(close)
        self.slow_ma.update_raw(close)
        self.rsi.update_raw(close)
        if self.fast_ma.initialized and self.slow_ma.initialized and self.rsi.initialized:
            self._remember_averages()

    def _indicators_ready(self) -> bool:
        return bool(
            self.fast_ma.initialized
            and self.slow_ma.initialized
            and self.rsi.initialized
            and self.previous_fast is not None
            and self.previous_slow is not None
        )

    def _remember_averages(self) -> None:
        if self.fast_ma.initialized and self.slow_ma.initialized:
            self.previous_fast = self.fast_ma.value
            self.previous_slow = self.slow_ma.value

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, signal: int, is_long: bool, is_short: bool, price: float) -> None:
        """Open one managed fraction; a reversal closes reduce-only first."""
        if (signal > 0 and is_long) or (signal < 0 and is_short):
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self.fast_ma.reset()
        self.slow_ma.reset()
        self.rsi.reset()
        self.previous_fast = None
        self.previous_slow = None
        self._exit_pending = False
        self._deferred_entry = None
