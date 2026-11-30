from __future__ import annotations

from dataclasses import dataclass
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-cross-rsi-divergence"


@dataclass(frozen=True)
class SignalState:
    """Completed-bar values needed to reproduce the Pine signal sequence."""

    close: float
    ema5: float
    ema10: float
    ema13: float
    ema26: float
    rsi: float


@dataclass(frozen=True)
class SignalAction:
    """Return one ordered source action as kind, entry identifier, and side."""

    kind: str
    entry_id: str
    side: OrderSide


def crossed_over(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return Pine-compatible crossover semantics for two numeric series."""
    return left > right and previous_left <= previous_right


def crossed_under(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return Pine-compatible crossunder semantics for two numeric series."""
    return left < right and previous_left >= previous_right


def signal_actions(
    previous: SignalState,
    current: SignalState,
    *,
    rsi_oversold: float = 30.0,
    rsi_overbought: float = 70.0,
) -> tuple[SignalAction, ...]:
    """Return source actions in Pine evaluation order for one completed bar."""
    actions: list[SignalAction] = []
    cross_up = crossed_over(
        previous.ema13,
        previous.ema26,
        current.ema13,
        current.ema26,
    )
    cross_down = crossed_under(
        previous.ema13,
        previous.ema26,
        current.ema13,
        current.ema26,
    )

    if cross_up:
        actions.append(SignalAction("entry", "Long", OrderSide.BUY))
    elif cross_down:
        actions.append(SignalAction("entry", "Short", OrderSide.SELL))

    if cross_up and crossed_over(
        previous.close,
        previous.ema26,
        current.close,
        current.ema26,
    ):
        actions.append(SignalAction("close", "Long", OrderSide.BUY))
    elif cross_down and crossed_under(
        previous.close,
        previous.ema26,
        current.close,
        current.ema26,
    ):
        actions.append(SignalAction("close", "Short", OrderSide.SELL))

    bullish_divergence = crossed_under(
        previous.close,
        previous.ema13,
        current.close,
        current.ema13,
    ) and crossed_under(previous.rsi, rsi_oversold, current.rsi, rsi_oversold)
    bearish_divergence = crossed_over(
        previous.close,
        previous.ema13,
        current.close,
        current.ema13,
    ) and crossed_over(previous.rsi, rsi_overbought, current.rsi, rsi_overbought)
    if bullish_divergence:
        actions.append(SignalAction("entry", "Bullish Divergence", OrderSide.BUY))
    if bearish_divergence:
        actions.append(SignalAction("entry", "Bearish Divergence", OrderSide.SELL))

    is_uptrend = current.close > current.ema5 and current.close > current.ema10
    is_downtrend = current.close < current.ema5 and current.close < current.ema10
    if (
        cross_up
        and current.close > current.ema13
        and current.close > current.ema26
        and is_uptrend
        and current.rsi < rsi_oversold
    ):
        actions.append(SignalAction("entry", "Buy", OrderSide.BUY))
    if (
        cross_down
        and current.close < current.ema13
        and current.close < current.ema26
        and is_downtrend
        and current.rsi > rsi_overbought
    ):
        actions.append(SignalAction("entry", "Sell", OrderSide.SELL))
    return tuple(actions)


class EmaCrossRsiDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults of FMZ strategy 451399."""

    instrument_id: InstrumentId
    bar_type: BarType
    trend_fast_period: PositiveInt = 5
    trend_slow_period: PositiveInt = 10
    fast_ema_period: PositiveInt = 13
    slow_ema_period: PositiveInt = 26
    rsi_period: PositiveInt = 7
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.767095


class EmaCrossRsiDivergence(Strategy):
    """Two-hour bar port of FMZ strategy 451399.

    The source labels EMA(5) and EMA(10) as a 30-minute trend, but it computes
    every indicator from the same two-hour source bars. Entries use Pine's
    default zero-pyramiding behavior, and the source defines no protective
    stop-loss or take-profit orders.

    Managed runtime contract (V3): one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot (the source
    fixed 1-unit order maps to ``order_fraction``). An opposite entry closes the open
    position reduce-only first and opens the new side only once flat with no working
    orders, instead of one double-size netting order. A migration-added percent stop
    (``stop_loss_pct``) from the actual average fill, checked on completed bars,
    cancels orders and latches reduce-only closes until actually flat with no pending
    orders.
    """

    def __init__(self, config: EmaCrossRsiDivergenceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, str, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.trend_fast_ema = ExponentialMovingAverage(config.trend_fast_period)
        self.trend_slow_ema = ExponentialMovingAverage(config.trend_slow_period)
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_state: SignalState | None = None
        self._active_entry_id: str | None = None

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
            self._consume_bar(data, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._consume_bar(bar, execute=True)

    def _consume_bar(self, bar: Bar, *, execute: bool) -> None:
        """Update indicators and optionally execute the ordered live-bar actions."""
        close = bar.close.as_double()
        self.trend_fast_ema.update_raw(close)
        self.trend_slow_ema.update_raw(close)
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.rsi.update_raw(close)
        current = self._indicator_state(close)
        if current is None:
            return
        previous = self._previous_state
        self._previous_state = current
        if not execute:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if (self._exit_pending or self._stop_breached(bar)) and self._latch_exit():
            return
        if previous is None or self._has_pending_orders():
            return
        for action in signal_actions(
            previous,
            current,
            rsi_oversold=float(self.config.rsi_oversold),
            rsi_overbought=float(self.config.rsi_overbought),
        ):
            if action.kind == "close":
                self._close_matching_entry(action.entry_id)
            else:
                if self._enter(action.side, action.entry_id, close):
                    break

    def _indicator_state(self, close: float) -> SignalState | None:
        """Return one ready state containing close, four EMA values, and RSI."""
        indicators = (
            self.trend_fast_ema,
            self.trend_slow_ema,
            self.fast_ema,
            self.slow_ema,
            self.rsi,
        )
        if not all(indicator.initialized for indicator in indicators):
            return None
        return SignalState(
            close=close,
            ema5=float(self.trend_fast_ema.value),
            ema10=float(self.trend_slow_ema.value),
            ema13=float(self.fast_ema.value),
            ema26=float(self.slow_ema.value),
            rsi=float(self.rsi.value),
        )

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

    def _close_matching_entry(self, entry_id: str) -> None:
        """Close only the position opened by the source entry identifier."""
        if self._active_entry_id != entry_id:
            return
        has_position = self.portfolio.is_net_long(
            self.config.instrument_id
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if not has_position:
            return
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._active_entry_id = None

    def _enter(self, side: OrderSide, entry_id: str, price: float) -> bool:
        """Open one managed-size entry, or close the opposite side first.

        Returns whether the action was consumed (submitted or reversal scheduled).
        """
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return False
        if is_long or is_short:
            self._pending_reversal = (side, entry_id, price)
            self._active_entry_id = None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return self._open(side, entry_id, price)

    def _open(self, side: OrderSide, entry_id: str, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._active_entry_id = entry_id
        return True

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ) or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        self._active_entry_id = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.trend_fast_ema.reset()
        self.trend_slow_ema.reset()
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self._previous_state = None
        self._active_entry_id = None
        self._exit_pending = False
        self._pending_reversal = None
