from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class DojiState:
    """Persistent Pine series values needed by the next closed bar."""

    closes: tuple[float, ...] = ()
    short_entry_price: float = 0.0


@dataclass(frozen=True)
class DojiDecision:
    """Return the source order commands and next persistent state."""

    enter_long: bool
    enter_short: bool
    close_all: bool
    state: DojiState


def doji_decision(
    *,
    state: DojiState,
    open_price: float,
    high: float,
    low: float,
    close: float,
    take_profit_pips: float,
    stop_loss_pips: float,
    min_body_pips: float,
) -> DojiDecision:
    """Evaluate one closed bar in the same statement order as the Pine source."""
    close_two_bars_ago = state.closes[-2] if len(state.closes) >= 2 else None
    is_doji = abs(close - open_price) <= min_body_pips and open_price == close

    short_entry_price = state.short_entry_price
    if is_doji and close_two_bars_ago is not None and close < close_two_bars_ago:
        short_entry_price = close
    enter_short = short_entry_price > 0.0
    if short_entry_price > 0.0 and low <= short_entry_price - take_profit_pips:
        short_entry_price = 0.0
    if short_entry_price > 0.0 and high >= short_entry_price + stop_loss_pips:
        short_entry_price = 0.0

    long_entry_price = 0.0
    if is_doji and close_two_bars_ago is not None and close > close_two_bars_ago:
        long_entry_price = close
    enter_long = long_entry_price > 0.0
    if long_entry_price > 0.0 and high >= long_entry_price + take_profit_pips:
        long_entry_price = 0.0
    if long_entry_price > 0.0 and low <= long_entry_price - stop_loss_pips:
        long_entry_price = 0.0

    # The source's final inverse comparisons clear every surviving long signal.
    if long_entry_price > 0.0 and high <= long_entry_price + take_profit_pips:
        long_entry_price = 0.0
    if long_entry_price > 0.0 and low >= long_entry_price - stop_loss_pips:
        long_entry_price = 0.0

    next_closes = (*state.closes[-1:], close)
    return DojiDecision(
        enter_long=enter_long,
        enter_short=enter_short,
        close_all=not enter_long and not enter_short,
        state=DojiState(closes=next_closes, short_entry_price=short_entry_price),
    )


STRATEGY_SLUG = "doji-reversal-candlestick"


def protective_stop_hit(
    *, is_long: bool, avg_open_price: float, high: float, low: float, stop_pct: float
) -> bool:
    """Return whether the bar range crossed the stop anchored to the actual fill price."""
    if is_long:
        return low <= avg_open_price * (1.0 - stop_pct / 100.0)
    return high >= avg_open_price * (1.0 + stop_pct / 100.0)


class DojiReversalCandlestickConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 440100."""

    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pips: PositiveFloat = 10.0
    stop_loss_pips: PositiveFloat = 10.0
    min_body_pips: PositiveFloat = 0.5
    protective_stop_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0077
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018


class DojiReversalCandlestick(Strategy):
    """Trade exact doji reversals using the source's persistent price state."""

    def __init__(self, config: DojiReversalCandlestickConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.001 <= config.protective_stop_pct < 100.0:
            raise ValueError("protective_stop_pct must be in [0.001, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = DojiState()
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
            self._evaluate(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        decision = self._evaluate(bar)
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not self._exit_pending and positions:
            position = positions[0]
            if protective_stop_hit(
                is_long=position.is_long,
                avg_open_price=float(position.avg_px_open),
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                stop_pct=float(self.config.protective_stop_pct),
            ):
                # Treat the fill-anchored stop like the source stop: drop the persistent
                # short signal so the next bar does not immediately re-open it.
                self._state = replace(self._state, short_entry_price=0.0)
                self._exit_pending = True
        if self._exit_pending:
            if self._continue_exit(bool(positions)):
                return
            positions = []

        if decision.close_all:
            if positions:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # Pine submits Long first and Short second, so Short controls a dual signal.
        side = OrderSide.SELL if decision.enter_short else OrderSide.BUY
        if self._has_pending():
            return
        if positions:
            position = positions[0]
            already_aligned = (position.is_long and side == OrderSide.BUY) or (
                position.is_short and side == OrderSide.SELL
            )
            if already_aligned:
                return
            # Same-bar reversal: reduce-only close of the actual position, then a separate
            # opening order sized with the still-open old gross counted by the snapshot.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        quantity = self._entry_quantity(bar.close.as_double())
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _continue_exit(self, has_position: bool) -> bool:
        """Keep the risk-exit latch until the account is flat with no pending orders."""
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id)
        )

    def _entry_quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot; never assume flat."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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

    def _evaluate(self, bar: Bar) -> DojiDecision:
        """Advance the source-compatible state for one bar."""
        decision = doji_decision(
            state=self._state,
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            take_profit_pips=float(self.config.take_profit_pips),
            stop_loss_pips=float(self.config.stop_loss_pips),
            min_body_pips=float(self.config.min_body_pips),
        )
        self._state = decision.state
        return decision

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state = DojiState()
        self._exit_pending = False
