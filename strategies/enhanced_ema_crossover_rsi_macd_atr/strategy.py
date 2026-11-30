from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "enhanced-ema-crossover-rsi-macd-atr"


def crossed_over(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly above the slow series."""
    return previous_fast <= previous_slow and fast > slow


def crossed_under(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast series crossed strictly below the slow series."""
    return previous_fast >= previous_slow and fast < slow


def entry_direction(
    *,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    rsi: float,
    macd_line: float,
    signal_line: float,
    atr: float,
    previous_atr: float,
    rsi_upper: float,
    rsi_lower: float,
    atr_growth_factor: float,
) -> OrderSide | None:
    """Return the source entry side after applying every strict filter."""
    volatility_expanded = atr > previous_atr * atr_growth_factor
    if not volatility_expanded:
        return None
    if (
        crossed_over(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
        and rsi < rsi_upper
        and macd_line > signal_line
    ):
        return OrderSide.BUY
    if (
        crossed_under(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
        and rsi > rsi_lower
        and macd_line < signal_line
    ):
        return OrderSide.SELL
    return None


def exit_levels(
    *,
    side: OrderSide,
    close: float,
    stop_loss_points: float,
    take_profit_points: float,
) -> tuple[float, float]:
    """Return the fixed ``(stop_loss, take_profit)`` prices for a signal bar."""
    if side == OrderSide.BUY:
        return close - stop_loss_points, close + take_profit_points
    return close + stop_loss_points, close - take_profit_points


class EnhancedEmaCrossoverRsiMacdAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric inputs of FMZ strategy 449851."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 8
    slow_ema_period: PositiveInt = 14
    rsi_period: PositiveInt = 14
    rsi_upper: PositiveFloat = 70.0
    rsi_lower: PositiveFloat = 30.0
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    atr_period: PositiveInt = 14
    atr_growth_factor: PositiveFloat = 1.1
    stop_loss_points: PositiveFloat = 100.0
    take_profit_points: PositiveFloat = 200.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00589
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0079
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EnhancedEmaCrossoverRsiMacdAtr(Strategy):
    """One-hour bar port of the enhanced EMA crossover from FMZ strategy 449851.

    A completed bar updates all indicators before signal evaluation. The MACD
    line is EMA(12) minus EMA(26), and its signal line is EMA(9) of that
    difference. Stop and target prices are frozen from the signal bar close,
    matching the source's conditional ``strategy.exit`` call.

    Managed runtime contract: the bracket entry is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (``order_fraction`` replaces the
    legacy fixed 1-unit order); its point stop-loss and take-profit children are
    reduce-only. A qualifying opposite crossover cancels the old bracket, closes the
    position reduce-only and defers the new bracket until the account is flat with no
    open or in-flight orders (dropped at the next bar). A position found without any
    resting bracket child or in-flight order (e.g. after a restart) is closed through a
    persistent reduce-only exit latch; no entry is taken on that path.
    """

    def __init__(self, config: EnhancedEmaCrossoverRsiMacdAtrConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.rsi = RelativeStrengthIndex(
            config.rsi_period,
            ma_type=MovingAverageType.WILDER,
        )
        self.macd_fast_ema = ExponentialMovingAverage(config.macd_fast_period)
        self.macd_slow_ema = ExponentialMovingAverage(config.macd_slow_period)
        self.macd_signal_ema = ExponentialMovingAverage(config.macd_signal_period)
        self.atr = AverageTrueRange(
            config.atr_period,
            ma_type=MovingAverageType.WILDER,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        previous = self._indicator_state()
        self._update_indicators(bar)
        current = self._indicator_state()
        side = None
        if previous is not None and current is not None:
            side = entry_direction(
                previous_fast_ema=previous[0],
                previous_slow_ema=previous[1],
                fast_ema=current[0],
                slow_ema=current[1],
                rsi=current[2],
                macd_line=current[3],
                signal_line=current[4],
                atr=current[5],
                previous_atr=previous[5],
                rsi_upper=float(self.config.rsi_upper),
                rsi_lower=float(self.config.rsi_lower),
                atr_growth_factor=float(self.config.atr_growth_factor),
            )
        self._on_signal(side, bar.close.as_double())

    def _on_signal(self, side: OrderSide | None, close: float) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._has_pending_orders()
        if self._exit_pending or unprotected:
            # A position without its bracket children is closed; no entry on this path.
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None:
            return
        same_side = (side == OrderSide.BUY and is_long) or (
            side == OrderSide.SELL and is_short
        )
        if same_side:
            return
        if is_long or is_short:
            # Replace the prior bracket: close first, open only once actually flat.
            self._deferred_entry = (side, close)
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_entry(side, close)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.rsi.update_raw(close)
        self.macd_fast_ema.update_raw(close)
        self.macd_slow_ema.update_raw(close)
        macd_line = float(self.macd_fast_ema.value - self.macd_slow_ema.value)
        self.macd_signal_ema.update_raw(macd_line)
        self.atr.update_raw(high, low, close)

    def _indicator_state(self) -> tuple[float, float, float, float, float, float] | None:
        """Return ready indicator values in signal-evaluation order."""
        if not (
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.rsi.initialized
            and self.macd_fast_ema.initialized
            and self.macd_slow_ema.initialized
            and self.macd_signal_ema.initialized
            and self.atr.initialized
        ):
            return None
        macd_line = float(self.macd_fast_ema.value - self.macd_slow_ema.value)
        return (
            float(self.fast_ema.value),
            float(self.slow_ema.value),
            float(self.rsi.value),
            macd_line,
            float(self.macd_signal_ema.value),
            float(self.atr.value),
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel orders and keep closing until actually flat with nothing pending.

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

    def on_position_closed(self, event) -> None:
        if self._exit_pending and self._is_flat() and not self._has_pending_orders():
            self._exit_pending = False
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        if self._deferred_entry is None or self._exit_pending:
            return
        if not self._is_flat() or self._has_pending_orders():
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        self._submit_entry(side, close)

    def _submit_entry(self, side: OrderSide, close: float) -> None:
        """Submit a managed-size entry with fixed reduce-only point exits."""
        assert self.instrument is not None
        stop_loss, take_profit = exit_levels(
            side=side,
            close=close,
            stop_loss_points=float(self.config.stop_loss_points),
            take_profit_points=float(self.config.take_profit_points),
        )
        if stop_loss <= 0.0 or take_profit <= 0.0:
            return
        try:
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Entry bracket rejected by instrument precision: {exc}")
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=target_price,
            tp_post_only=False,
            sl_trigger_price=stop_price,
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self.macd_fast_ema.reset()
        self.macd_slow_ema.reset()
        self.macd_signal_ema.reset()
        self.atr.reset()
        self._exit_pending = False
        self._deferred_entry = None
