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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import ClientOrderId, InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-moving-average-trading-strategy"


class _SimpleMovingAverage:
    """Maintain a Pine-compatible SMA over closed source bars."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _TripleSmaSignals:
    """Return pair crossovers and crossunders in source execution order."""

    PAIRS = ("ma12", "ma13", "ma23")

    def __init__(self, ma1_period: int, ma2_period: int, ma3_period: int) -> None:
        self._averages = (
            _SimpleMovingAverage(ma1_period),
            _SimpleMovingAverage(ma2_period),
            _SimpleMovingAverage(ma3_period),
        )
        self._previous: tuple[float, float, float] | None = None

    def update(self, close: float) -> dict[str, tuple[bool, bool]]:
        """Return a mapping of pair name to crossover and crossunder flags."""
        values = tuple(average.update(close) for average in self._averages)
        empty = {pair: (False, False) for pair in self.PAIRS}
        if any(value is None for value in values):
            return empty

        current = (float(values[0]), float(values[1]), float(values[2]))
        previous = self._previous
        self._previous = current
        if previous is None:
            return empty

        result: dict[str, tuple[bool, bool]] = {}
        for pair, left_index, right_index in (
            ("ma12", 0, 1),
            ("ma13", 0, 2),
            ("ma23", 1, 2),
        ):
            crossed_over = (
                previous[left_index] <= previous[right_index]
                and current[left_index] > current[right_index]
            )
            crossed_under = (
                previous[left_index] >= previous[right_index]
                and current[left_index] < current[right_index]
            )
            result[pair] = crossed_over, crossed_under
        return result

    def reset(self) -> None:
        for average in self._averages:
            average.reset()
        self._previous = None


def _select_action(
    crosses: dict[str, tuple[bool, bool]],
    enabled_pairs: tuple[str, ...],
    active_pair: str | None,
) -> tuple[str | None, str | None]:
    """Return the next action and pair while preserving Pine entry ownership."""
    if active_pair is not None:
        if active_pair in enabled_pairs and crosses[active_pair][1]:
            return "exit", active_pair
        return None, active_pair
    for pair in _TripleSmaSignals.PAIRS:
        if pair in enabled_pairs and crosses[pair][0]:
            return "enter", pair
    return None, None


class TripleMovingAverageTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_period: PositiveInt = 50
    ma2_period: PositiveInt = 100
    ma3_period: PositiveInt = 200
    trade_ma12_crosses: bool = True
    trade_ma13_crosses: bool = True
    trade_ma23_crosses: bool = True
    take_profit_percent: PositiveFloat = 30.0
    stop_loss_percent: PositiveFloat = 15.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class TripleMovingAverageTradingStrategy(Strategy):
    """Trade long-only SMA crossovers with pair-owned exits and fixed stops.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). The legacy fixed
    ``trade_notional`` of 10000 maps to leverage 1 x order_fraction 0.1 of the 100000
    initial capital. The source stop-loss/take-profit levels are kept; after a restart
    they are rebuilt from the actual average fill (``avg_px_open``), and a long without
    a strategy position record is closed. Stop/target exits cancel open orders and
    close reduce-only, latched until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart-safe stop
    rebuild and exit latch.
    """

    def __init__(self, config: TripleMovingAverageTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _TripleSmaSignals(
            config.ma1_period,
            config.ma2_period,
            config.ma3_period,
        )
        self._enabled_pairs = tuple(
            pair
            for pair, enabled in (
                ("ma12", config.trade_ma12_crosses),
                ("ma13", config.trade_ma13_crosses),
                ("ma23", config.trade_ma23_crosses),
            )
            if enabled
        )
        self._active_pair: str | None = None
        self._entry_order_id: ClientOrderId | None = None
        self._entry_signal_close: float | None = None
        self._take_profit_price: float | None = None
        self._stop_loss_price: float | None = None
        self._exit_pending = False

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
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        crosses = self._signals.update(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return

        if is_long:
            if self._stop_loss_price is None and not self._rebuild_levels():
                # Long without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            if self._stop_or_target_touched(bar):
                self._latch_exit(True)
                return
            action, _ = _select_action(
                crosses,
                self._enabled_pairs,
                self._active_pair,
            )
            if action == "exit":
                self._close_position()
            return

        self._clear_trade_state()
        action, pair = _select_action(crosses, self._enabled_pairs, None)
        if action == "enter" and pair is not None:
            self._enter_long(pair, bar.close.as_double())

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.client_order_id != self._entry_order_id:
            return
        fill_price = event.last_px.as_double()
        signal_close = self._entry_signal_close
        if signal_close is None:
            return
        self._take_profit_price = fill_price + (
            signal_close * self.config.take_profit_percent / 100.0
        )
        self._stop_loss_price = fill_price - (
            signal_close * self.config.stop_loss_percent / 100.0
        )
        self._entry_order_id = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _rebuild_levels(self) -> bool:
        """Rebuild source stop/target distances from the actual average fill after restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._stop_loss_price = entry - entry * self.config.stop_loss_percent / 100.0
        self._take_profit_price = entry + entry * self.config.take_profit_percent / 100.0
        return True

    def _enter_long(self, pair: str, signal_close: float) -> None:
        if signal_close <= 0.0 or self.instrument is None:
            return
        quantity = self._qty(signal_close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._active_pair = pair
        self._entry_order_id = order.client_order_id
        self._entry_signal_close = signal_close
        self.submit_order(order)

    def _stop_or_target_touched(self, bar: Bar) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        return bool(
            (self._stop_loss_price is not None and low <= self._stop_loss_price)
            or (
                self._take_profit_price is not None
                and high >= self._take_profit_price
            )
        )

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_trade_state(self) -> None:
        self._active_pair = None
        self._entry_order_id = None
        self._entry_signal_close = None
        self._take_profit_price = None
        self._stop_loss_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._clear_trade_state()
        self._exit_pending = False
