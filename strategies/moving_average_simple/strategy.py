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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


_FLAT = 0
_LONG = 1
_SHORT = -1


STRATEGY_SLUG = "moving-average-simple"


class MovingAverageSimpleStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    exit_ma_period: PositiveInt = 10
    entry_ma_period: PositiveInt = 20
    reference_ma_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.075


class MovingAverageSimpleStrategy(Strategy):
    """Trade both directions using the source strategy's close-to-SMA rules.

    A position exits when the close crosses the 10-period SMA against it. The
    strategy then evaluates the 20-period SMA entry rule on the same bar, so a
    close and a new entry can be requested together, matching the source flow.
    The 30-period SMA is retained because the source calculates it even though
    it does not use the result in a trading condition.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed amount is replaced
    by the shared capital-fraction decision with the Runtime exposure snapshot. The
    source actions are evaluated against the actual net position; when a close and an
    entry are requested on the same bar, the close is sent reduce-only first and the
    entry opens only once flat with nothing pending. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches until flat with nothing
    pending; no entry on that path.
    """

    def __init__(self, config: MovingAverageSimpleStrategyConfig) -> None:
        super().__init__(config)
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
        self._exit_ma = SimpleMovingAverage(int(config.exit_ma_period))
        self._entry_ma = SimpleMovingAverage(int(config.entry_ma_period))
        self._reference_ma = SimpleMovingAverage(int(config.reference_ma_period))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # An entry deferred behind a close that did not open before this bar is stale.
        self._deferred_entry = None
        close = bar.close.as_double()
        actions = self._update_signal(bar)
        if self._risk_exit(bar) or not actions:
            return
        closing = "close" in actions
        if closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        entry = next((action for action in actions if action != "close"), None)
        if entry is None:
            return
        side = OrderSide.BUY if entry == "buy" else OrderSide.SELL
        if closing:
            # The close is in flight: open only once flat with nothing pending.
            self._deferred_entry = (side, close)
            return
        if self._has_pending() or self._is_in_position():
            return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> tuple[str, ...]:
        """Update the averages and return the source actions for the actual position."""
        close = bar.close.as_double()
        self._update_indicators(close)
        if not self._indicators_ready():
            return ()
        actions, _ = self.signal_actions(
            position_state=self._actual_state(),
            close=close,
            exit_ma=float(self._exit_ma.value),
            entry_ma=float(self._entry_ma.value),
        )
        return actions

    def _actual_state(self) -> int:
        """Return the source position state from the actual net position."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return _LONG
        if self.portfolio.is_net_short(self.config.instrument_id):
            return _SHORT
        return _FLAT

    @staticmethod
    def signal_actions(
        *,
        position_state: int,
        close: float,
        exit_ma: float,
        entry_ma: float,
    ) -> tuple[tuple[str, ...], int]:
        """Return the ordered source actions and resulting logical state."""
        actions: list[str] = []
        state = position_state

        if state == _LONG and close < exit_ma:
            actions.append("close")
            state = _FLAT
        if state == _SHORT and close > exit_ma:
            actions.append("close")
            state = _FLAT

        if state == _FLAT:
            if close > entry_ma:
                actions.append("buy")
                state = _LONG
            elif close < entry_ma:
                actions.append("sell")
                state = _SHORT

        return tuple(actions), state

    def _update_indicators(self, close: float) -> None:
        self._exit_ma.update_raw(close)
        self._entry_ma.update_raw(close)
        self._reference_ma.update_raw(close)

    def _indicators_ready(self) -> bool:
        return (
            self._exit_ma.initialized
            and self._entry_ma.initialized
            and self._reference_ma.initialized
        )

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> None:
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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_ma.reset()
        self._entry_ma.reset()
        self._reference_ma.reset()
        self._exit_pending = False
        self._deferred_entry = None
