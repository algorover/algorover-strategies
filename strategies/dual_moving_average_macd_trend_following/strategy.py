from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType, PositionSide
from nautilus_trader.model.events import PositionClosed, PositionOpened
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-macd-trend-following"


class DualMovingAverageMacdTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pips: PositiveFloat = 5.0
    take_profit_pips: PositiveFloat = 10.0
    use_fixed_take_profit: bool = True
    fast_ma_period: PositiveInt = 50
    slow_ma_period: PositiveInt = 200
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    min_bars_between_trades: PositiveInt = 5
    trend_strength_period: PositiveInt = 10
    min_trend_strength: PositiveFloat = 0.4
    macd_threshold: float = 0.00005
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMovingAverageMacdTrendFollowing(Strategy):
    """Trade hourly dual-SMA trends on thresholded MACD crossovers.

    This ports FMZ strategy 474972. The trend-strength inputs are retained because
    they are public Pine inputs, although the source computes but never applies
    them. Protective prices use ten instrument ticks per source pip.

    Strategy Refactor V3 (2026-09-25): entries (only when flat with no pending
    orders) are sized by the shared managed capital fraction with the Runtime
    exposure snapshot; the legacy notional_fraction 2.0 maps to leverage 2 x
    order_fraction 1.0. Exits stay reduce-only on the actual position.

    Restart protection (2026-09-26): every live bar, a net position without an open
    (or in-flight) reduce-only stop gets its pip stop and target re-submitted from the
    cached position's ``avg_px_open``; without a single strategy position record, or
    when that stop is already crossed, the position is closed through a reduce-only
    exit latch that blocks entries until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageMacdTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("fast_ma_period must be less than slow_ma_period")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.stop_loss_pips < 0.1:
            raise ValueError("stop_loss_pips must be >= 0.1")
        if config.macd_threshold < 0.0:
            raise ValueError("macd_threshold must be non-negative")
        if not 0.1 <= config.min_trend_strength <= 1.0:
            raise ValueError("min_trend_strength must be between 0.1 and 1.0")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._bars_since_trade = 0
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        if self._restart_guard(bar.close.as_double()) or signals is None:
            return

        long_entry, short_entry, exit_long, exit_short = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if exit_long:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short:
            if exit_short:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        close = bar.close.as_double()
        if long_entry:
            self._enter(OrderSide.BUY, close)
        elif short_entry:
            self._enter(OrderSide.SELL, close)

    def _advance(
        self,
        close: float,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        self._bars_since_trade += 1
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not (
            self._fast_ma.initialized
            and self._slow_ma.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None

        signal = float(self._macd_signal.value)
        cross_up = self._crossed_up(macd, signal)
        cross_down = self._crossed_down(macd, signal)
        threshold_met = abs(macd - signal) > self.config.macd_threshold
        macd_cross_up = cross_up and threshold_met
        macd_cross_down = cross_down and threshold_met
        fast_ma = float(self._fast_ma.value)
        slow_ma = float(self._slow_ma.value)
        spacing_met = self._bars_since_trade >= int(self.config.min_bars_between_trades)
        long_entry = close > fast_ma > slow_ma and macd_cross_up and spacing_met
        short_entry = close < fast_ma < slow_ma and macd_cross_down and spacing_met
        exit_long = macd_cross_down or close < fast_ma
        exit_short = macd_cross_up or close > fast_ma

        self._previous_macd = macd
        self._previous_signal = signal
        if long_entry or short_entry:
            self._bars_since_trade = 0
        if not trade:
            return None
        return long_entry, short_entry, exit_long, exit_short

    def _crossed_up(self, macd: float, signal: float) -> bool:
        return (
            self._previous_macd is not None
            and self._previous_signal is not None
            and macd > signal
            and self._previous_macd <= self._previous_signal
        )

    def _crossed_down(self, macd: float, signal: float) -> bool:
        return (
            self._previous_macd is not None
            and self._previous_signal is not None
            and macd < signal
            and self._previous_macd >= self._previous_signal
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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

    def on_position_opened(self, event: PositionOpened) -> None:
        if event.instrument_id != self.config.instrument_id or self.instrument is None:
            return
        self._submit_protection(
            event.side == PositionSide.LONG, event.quantity, float(event.avg_px_open),
        )

    def _protection_prices(self, is_long: bool, entry: float) -> tuple[float, float]:
        """Return ``(stop, take_profit)`` pip offsets from the average entry price."""
        pip_value = self.instrument.price_increment.as_double() * 10.0
        stop_offset = self.config.stop_loss_pips * pip_value
        take_profit_offset = self.config.take_profit_pips * pip_value
        if is_long:
            return entry - stop_offset, entry + take_profit_offset
        return entry + stop_offset, entry - take_profit_offset

    def _submit_protection(self, is_long: bool, quantity, entry: float) -> None:
        stop_price, take_profit_price = self._protection_prices(is_long, entry)
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
        )
        self.submit_order(stop_order)
        if self.config.use_fixed_take_profit:
            take_profit_order = self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=exit_side,
                quantity=quantity,
                price=self.instrument.make_price(take_profit_price),
                reduce_only=True,
            )
            self.submit_order(take_profit_order)

    def _restart_guard(self, close: float) -> bool:
        """Re-create a lost reduce-only stop after a restart; True while the exit latch runs.

        Orders pending acceptance count as present, so an in-flight stop is never duplicated.
        """
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            return self._latch_exit()
        is_long = self.portfolio.is_net_long(instrument_id)
        if not (is_long or self.portfolio.is_net_short(instrument_id)):
            return False
        if self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id):
            return False
        open_orders = self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        if any(
            order.is_reduce_only
            and order.order_type in (OrderType.STOP_MARKET, OrderType.STOP_LIMIT)
            for order in open_orders
        ):
            return False
        positions = self.cache.positions_open(instrument_id=instrument_id, strategy_id=self.id)
        entry = float(positions[0].avg_px_open) if len(positions) == 1 else 0.0
        if entry <= 0.0 or positions[0].is_long != is_long:
            return self._latch_exit()
        stop, _ = self._protection_prices(is_long, entry)
        if stop <= 0.0 or (close <= stop if is_long else close >= stop):
            return self._latch_exit()
        for order in open_orders:
            if order.is_reduce_only:
                self.cancel_order(order)
        self._submit_protection(is_long, positions[0].quantity, entry)
        return False

    def _latch_exit(self) -> bool:
        """Cancel orders and close reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_position_closed(self, event: PositionClosed) -> None:
        if event.instrument_id == self.config.instrument_id:
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._previous_macd = None
        self._previous_signal = None
        self._bars_since_trade = 0
        self._exit_pending = False
