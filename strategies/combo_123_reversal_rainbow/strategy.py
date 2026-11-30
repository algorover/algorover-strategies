from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def _next_reversal_position(
    close_two_bars_ago: float,
    previous_close: float,
    close: float,
    fast: float,
    slow: float,
    level: float,
    prior: int,
) -> int:
    """Return the persistent 123 reversal component position."""
    if (
        close_two_bars_ago < previous_close
        and close > previous_close
        and fast < slow
        and fast > level
    ):
        return 1
    if (
        close_two_bars_ago > previous_close
        and close < previous_close
        and fast > slow
        and fast < level
    ):
        return -1
    return prior


def _next_rainbow_position(close: float, average: float, prior: int) -> int:
    """Return the persistent rainbow component position from oscillator sign."""
    if close > average:
        return 1
    if close < average:
        return -1
    return prior


class Combo123ReversalRainbowConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    rainbow_length: PositiveInt = 2
    rainbow_lookback: PositiveInt = 10
    reverse: bool = False
    warmup_days: PositiveInt = 2


class Combo123ReversalRainbow(Strategy):
    """Combine persistent 123 reversal and rainbow oscillator directions.

    FMZ strategy 442947 enters only when both components agree and closes the
    entire position whenever they disagree. The source uses one-hour bars and
    defines no stop-loss or take-profit orders.
    """

    def __init__(self, config: Combo123ReversalRainbowConfig) -> None:
        super().__init__(config)

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.reversal_length),
            int(config.d_length),
            int(config.k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._rainbow_mas = [
            SimpleMovingAverage(int(config.rainbow_length)) for _ in range(10)
        ]
        self._closes: deque[float] = deque(maxlen=int(config.rainbow_lookback))
        self._recent_closes: deque[float] = deque(maxlen=3)
        self._reversal_position = 0
        self._rainbow_position = 0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        desired = self._advance(bar)
        if desired is not None:
            self._rebalance(desired, bar.close.as_double())

    def _advance(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._stoch.update_raw(high, low, close)
        self._recent_closes.append(close)

        stage_value = close
        all_rainbow_ready = True
        rainbow_values: list[float] = []
        for moving_average in self._rainbow_mas:
            moving_average.update_raw(stage_value)
            if not moving_average.initialized:
                all_rainbow_ready = False
                break
            stage_value = float(moving_average.value)
            rainbow_values.append(stage_value)

        self._closes.append(close)
        reversal_ready = self._stoch.initialized and len(self._recent_closes) == 3
        if reversal_ready:
            self._reversal_position = _next_reversal_position(
                self._recent_closes[0],
                self._recent_closes[1],
                self._recent_closes[2],
                float(self._stoch.value_k),
                float(self._stoch.value_d),
                float(self.config.level),
                self._reversal_position,
            )

        rainbow_ready = (
            all_rainbow_ready
            and len(rainbow_values) == 10
            and len(self._closes) == int(self.config.rainbow_lookback)
        )
        if rainbow_ready:
            highest_close = max(self._closes)
            lowest_close = min(self._closes)
            if highest_close != lowest_close:
                self._rainbow_position = _next_rainbow_position(
                    close,
                    sum(rainbow_values) / 10.0,
                    self._rainbow_position,
                )

        if not reversal_ready or not rainbow_ready:
            return None
        if self._reversal_position == self._rainbow_position:
            desired = self._reversal_position
        else:
            desired = 0
        return -desired if self.config.reverse else desired

    def _rebalance(self, desired: int, close: float) -> None:
        """按每根实时 K 线的目标与真实持仓收敛，并撤销过期增仓单。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        target_side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            stale = (target_side is None or order.side != target_side
                     or (desired == 1 and is_short) or (desired == -1 and is_long))
            # SUBMITTED/PENDING_UPDATE 也可能在途；只排除已经请求撤销的委托。
            cancellable = order.is_open or order.is_inflight or order.is_active_local
            if stale and cancellable and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_short) or (desired == -1 and is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if desired == 1 and not is_long:
            self._enter(OrderSide.BUY, close)
        elif desired == -1 and not is_short:
            self._enter(OrderSide.SELL, close)

    def _pending_orders(self) -> list:
        """合并开放和在途委托，同一对象只处理一次。"""
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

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
        """从当前权益、持仓和预留开仓单取得 V3 受管开仓量。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except RuntimeError:
            # 快照不可用时禁止增仓；平仓仍走独立 reduce-only 路径。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-rainbow", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-rainbow", instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        for moving_average in self._rainbow_mas:
            moving_average.reset()
        self._closes.clear()
        self._recent_closes.clear()
        self._reversal_position = 0
        self._rainbow_position = 0
