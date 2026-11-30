from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _SuperTrendSignal:
    """Reproduce Pine ATR smoothing, recursive bands, and trend changes."""

    def __init__(self, atr_period: int, atr_multiplier: float) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self._previous_close: float | None = None
        self._atr_seed: list[float] = []
        self._atr: float | None = None
        self._final_upper: float | None = None
        self._final_lower: float | None = None
        self._trend = 1

    def update(
        self,
        high: float,
        low: float,
        close: float,
    ) -> tuple[int, float, bool, bool] | None:
        """Return trend, SuperTrend value, buy flag, and sell flag."""
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )

        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.atr_period:
                self._atr = sum(self._atr_seed) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        previous_close = self._previous_close
        self._previous_close = close
        if self._atr is None:
            return None

        midpoint = (high + low) / 2.0
        upper_basic = midpoint + self.atr_multiplier * self._atr
        lower_basic = midpoint - self.atr_multiplier * self._atr
        previous_upper = self._final_upper
        previous_lower = self._final_lower
        previous_trend = self._trend

        if previous_upper is None or previous_lower is None or previous_close is None:
            self._final_upper = upper_basic
            self._final_lower = lower_basic
        else:
            self._final_upper = (
                upper_basic
                if upper_basic < previous_upper or previous_close > previous_upper
                else previous_upper
            )
            self._final_lower = (
                lower_basic
                if lower_basic > previous_lower or previous_close < previous_lower
                else previous_lower
            )
            if close > previous_upper:
                self._trend = 1
            elif close < previous_lower:
                self._trend = -1

        supertrend = self._final_lower if self._trend == 1 else self._final_upper
        buy_signal = self._trend == 1 and previous_trend == -1
        sell_signal = self._trend == -1 and previous_trend == 1
        return self._trend, supertrend, buy_signal, sell_signal

    def reset(self) -> None:
        self._previous_close = None
        self._atr_seed.clear()
        self._atr = None
        self._final_upper = None
        self._final_lower = None
        self._trend = 1


def _group_exit_price(
    side: OrderSide,
    open_price: float,
    high: float,
    low: float,
    stop: float,
    target: float,
) -> float | None:
    """Return the first touched exit using Pine's assumed intrabar price path."""
    stop_hit = low <= stop if side == OrderSide.BUY else high >= stop
    target_hit = high >= target if side == OrderSide.BUY else low <= target
    if not stop_hit and not target_hit:
        return None
    if stop_hit and not target_hit:
        return stop
    if target_hit and not stop_hit:
        return target

    high_first = abs(open_price - high) < abs(open_price - low)
    if side == OrderSide.BUY:
        return target if high_first else stop
    return stop if high_first else target


STRATEGY_SLUG = "dynamic-position-sizing-supertrend"


def risk_size_multiplier(risk_fraction: float, price: float, stop_distance: float) -> float:
    """Source risk sizing (risk / stop distance) as a multiplier bounded at 1; 0 when invalid."""
    if price <= 0.0 or stop_distance <= 0.0:
        return 0.0
    return min(1.0, float(risk_fraction) * price / stop_distance)


class DynamicPositionSizingSuperTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    risk_fraction: PositiveFloat = 0.01
    reward_risk_ratio: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicPositionSizingSuperTrend(Strategy):
    """Trade SuperTrend reversals with risk-scaled managed sizing and grouped exits.

    Managed runtime (Strategy Refactor V3): the source quantity floor(balance x
    risk_fraction / stop distance) maps to ``order_fraction`` of ``initial_capital``
    x ``leverage`` times the bounded ``strategy_size_multiplier`` min(1,
    risk_fraction x price / stop distance), through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. A touched
    group stop or target cancels open orders and latches a reduce-only exit until
    flat with nothing pending; a queued reversal opens only from
    ``on_position_closed`` once flat with no pending orders. After a restart a
    missing group is rebuilt from ``avg_px_open`` and the current SuperTrend line;
    if that is not possible (no strategy record, line on the wrong side, warm-up)
    the position is latch-closed.
    """

    def __init__(self, config: DynamicPositionSizingSuperTrendConfig) -> None:
        super().__init__(config)
        if config.risk_fraction > 1.0:
            raise ValueError("risk_fraction must be <= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SuperTrendSignal(config.atr_period, config.atr_multiplier)
        self._group_stop: float | None = None
        self._group_target: float | None = None
        self._position_side: OrderSide | None = None
        self._pending_entry: tuple[OrderSide, float, float] | None = None
        self._stopping = False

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        instrument_id = self.config.instrument_id
        if self._exit_pending:
            self.cancel_all_orders(instrument_id)
            if self._has_position():
                self.close_all_positions(instrument_id, reduce_only=True)
                return
            if self._has_pending_orders():
                return
            self._exit_pending = False
        if self._has_position() and not self._restore_group(signal):
            # Restart without a rebuildable group stop: fail-safe latch close.
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        if signal is None or self._has_pending_orders():
            return

        _, supertrend, buy_signal, sell_signal = signal
        exit_touched = self._manage_group_exit(bar)
        desired_side = OrderSide.BUY if buy_signal else OrderSide.SELL if sell_signal else None
        if desired_side is None:
            return

        price = bar.close.as_double()
        if self._has_position():
            self._pending_entry = (desired_side, price, supertrend)
            if not exit_touched:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(desired_side, price, supertrend)

    def _update_signal(self, bar: Bar) -> tuple[int, float, bool, bool] | None:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _restore_group(self, signal: tuple[int, float, bool, bool] | None) -> bool:
        """Rebuild a missing group stop/target after a restart; False requests a latch.

        The stop is the current SuperTrend line when it still sits on the protective side
        of the cached ``avg_px_open``; the target keeps the entry ``reward_risk_ratio``.
        """
        if self._group_stop is not None and self._group_target is not None:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or signal is None:
            return False
        avg_px = float(positions[0].avg_px_open or 0.0)
        side = OrderSide.BUY if self.portfolio.is_net_long(self.config.instrument_id) else OrderSide.SELL
        stop = signal[1]
        distance = avg_px - stop if side == OrderSide.BUY else stop - avg_px
        if avg_px <= 0.0 or distance <= 0.0:
            return False
        self._position_side = side
        self._group_stop = stop
        self._group_target = (
            avg_px + self.config.reward_risk_ratio * distance
            if side == OrderSide.BUY
            else avg_px - self.config.reward_risk_ratio * distance
        )
        return True

    def _manage_group_exit(self, bar: Bar) -> bool:
        if self._group_stop is None or self._group_target is None:
            return False
        if self.portfolio.is_net_long(self.config.instrument_id):
            side = OrderSide.BUY
        elif self.portfolio.is_net_short(self.config.instrument_id):
            side = OrderSide.SELL
        else:
            return False
        exit_price = _group_exit_price(
            side,
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            self._group_stop,
            self._group_target,
        )
        if exit_price is None:
            return False
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def _has_position(self) -> bool:
        return self.portfolio.is_net_long(
            self.config.instrument_id,
        ) or self.portfolio.is_net_short(self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        stop_distance = price - stop if side == OrderSide.BUY else stop - price
        multiplier = risk_size_multiplier(self.config.risk_fraction, price, stop_distance)
        if multiplier <= 0.0:
            return
        quantity = self._qty(price, multiplier)
        if quantity is None:
            return
        self._position_side = side
        self._group_stop = stop
        self._group_target = (
            price + self.config.reward_risk_ratio * stop_distance
            if side == OrderSide.BUY
            else price - self.config.reward_risk_ratio * stop_distance
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_position_closed(self, event) -> None:
        """Clear the closed group and complete a queued reversal entry."""
        if event.instrument_id != self.config.instrument_id:
            return
        self._position_side = None
        self._group_stop = None
        self._group_target = None
        if self._stopping or self._pending_entry is None:
            return
        side, price, stop = self._pending_entry
        self._pending_entry = None
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending_orders():
            return
        # Actually flat with nothing pending: the exit latch is complete.
        self._exit_pending = False
        self._enter(side, price, stop)

    def on_stop(self) -> None:
        self._stopping = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signals.reset()
        self._group_stop = None
        self._group_target = None
        self._position_side = None
        self._pending_entry = None
        self._stopping = False
