from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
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


def stochastic_value(
    close: float,
    highs: tuple[float, ...],
    lows: tuple[float, ...],
) -> float | None:
    if not highs or len(highs) != len(lows):
        raise ValueError("highs and lows must be non-empty and equal length")
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


def reversal123_state(
    closes: tuple[float, float, float],
    *,
    fast: float,
    slow: float,
    level: float,
    previous: int,
) -> int:
    older, prior, current = closes
    if older < prior and current > prior and fast < slow and fast > level:
        return 1
    if older > prior and current < prior and fast > slow and fast < level:
        return -1
    return previous


class _ErgodicTsi:
    """Pine ETSI: triple-EMA momentum ratio with EMA signal sticky state."""

    def __init__(self, r: int, s: int, u: int, smooth: int) -> None:
        self._r1 = ExponentialMovingAverage(r)
        self._r2 = ExponentialMovingAverage(s)
        self._r3 = ExponentialMovingAverage(u)
        self._ar1 = ExponentialMovingAverage(r)
        self._ar2 = ExponentialMovingAverage(s)
        self._ar3 = ExponentialMovingAverage(u)
        self._signal = ExponentialMovingAverage(smooth)
        self.pos = 0
        self._prev_close: float | None = None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        self._prev_close = close
        abs_delta = abs(delta)
        self._r1.update_raw(delta)
        if self._r1.initialized:
            self._r2.update_raw(self._r1.value)
        if self._r2.initialized:
            self._r3.update_raw(self._r2.value)
        self._ar1.update_raw(abs_delta)
        if self._ar1.initialized:
            self._ar2.update_raw(self._ar1.value)
        if self._ar2.initialized:
            self._ar3.update_raw(self._ar2.value)
        if not self._r3.initialized or not self._ar3.initialized:
            return
        denom = float(self._ar3.value)
        xtsi = 0.0 if denom == 0.0 else 100.0 * float(self._r3.value) / denom
        self._signal.update_raw(xtsi)
        if not self._signal.initialized:
            return
        sig = float(self._signal.value)
        if xtsi > sig:
            self.pos = 1
        elif xtsi < sig:
            self.pos = -1

    @property
    def initialized(self) -> bool:
        return self._signal.initialized

    def reset(self) -> None:
        self._r1.reset()
        self._r2.reset()
        self._r3.reset()
        self._ar1.reset()
        self._ar2.reset()
        self._ar3.reset()
        self._signal.reset()
        self.pos = 0
        self._prev_close = None


class Combo123ReversalErgodicTsiConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stochastic_period: PositiveInt = 14
    stochastic_k_smoothing: PositiveInt = 1
    stochastic_d_period: PositiveInt = 3
    stochastic_level: PositiveFloat = 50.0
    etsi_r: PositiveInt = 4
    etsi_s: PositiveInt = 8
    etsi_u: PositiveInt = 6
    etsi_smooth: PositiveInt = 3
    trade_reverse: bool = False
    warmup_days: PositiveInt = 60


class Combo123ReversalErgodicTsi(Strategy):
    """123 reversal stochastic combo with Ergodic TSI filter.

    FMZ index 3821 (Multi-factor-Momentum-Reversal-Combo-Strategy.md). Pine
    ``Combo Backtest 123 Reversal & Ergodic TSI``: both legs must agree; flat when
    they disagree. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: Combo123ReversalErgodicTsiConfig) -> None:
        super().__init__(config)
        if config.stochastic_level >= 100.0:
            raise ValueError("stochastic_level must be less than 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.stochastic_period), 3)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._closes: deque[float] = deque(maxlen=history)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stochastic_k_smoothing))
        self._fast_stoch: deque[float] = deque(maxlen=int(config.stochastic_d_period))
        self._etsi = _ErgodicTsi(
            int(config.etsi_r),
            int(config.etsi_s),
            int(config.etsi_u),
            int(config.etsi_smooth),
        )
        self._reversal_pos = 0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._etsi.update(close)

        if len(self._closes) < 3 or len(self._highs) < self.config.stochastic_period:
            return None

        raw = stochastic_value(close, tuple(self._highs), tuple(self._lows))
        if raw is not None:
            self._raw_stoch.append(raw)
        if not self._raw_stoch or not self._etsi.initialized:
            return None

        fast_val = sum(self._raw_stoch) / len(self._raw_stoch)
        self._fast_stoch.append(fast_val)
        if len(self._fast_stoch) < self.config.stochastic_d_period:
            return None

        slow = sum(self._fast_stoch) / len(self._fast_stoch)
        closes3 = (self._closes[-3], self._closes[-2], self._closes[-1])
        self._reversal_pos = reversal123_state(
            closes3,
            fast=fast_val,
            slow=slow,
            level=float(self.config.stochastic_level),
            previous=self._reversal_pos,
        )

        combined = 0
        if self._reversal_pos == 1 and self._etsi.pos == 1:
            combined = 1
        elif self._reversal_pos == -1 and self._etsi.pos == -1:
            combined = -1

        if self.config.trade_reverse and combined != 0:
            combined = -combined

        # 每根实时 bar 按实际持仓收敛；挂单、平仓和 sizing 拒绝均不代表目标已完成。
        if trade:
            self._cancel_stale_open_orders(combined)
            if not self._has_pending():
                self._rebalance(combined, close)
        return combined

    def _rebalance(self, desired: int, close: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if desired == 1:
            if is_short:
                # 等平仓成交并确认 flat 后，再按真实敞口计算新开仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif desired == -1:
            if is_long:
                # 等平仓成交并确认 flat 后，再按真实敞口计算新开仓。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _cancel_stale_open_orders(self, desired: int) -> None:
        """目标归零、变向或仍有反向旧仓时，只撤过期增仓委托。"""
        trade_id = self.config.instrument_id
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL if desired == -1 else None
        opposite = (desired == 1 and self.portfolio.is_net_short(trade_id)) or (
            desired == -1 and self.portfolio.is_net_long(trade_id)
        )
        open_orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        for order in {id(order): order for order in (*open_orders, *inflight)}.values():
            if order.is_reduce_only:
                continue
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel and not order.is_closed:
                self.cancel_order(order)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """通过共享 V3 sizing 计算开仓量，显式计入当前持仓和挂单暴露。"""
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
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-123-reversal-ergodic-tsi",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-123-reversal-ergodic-tsi",
            instrument_id=str(self.config.instrument_id),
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_stoch.clear()
        self._etsi = _ErgodicTsi(
            int(self.config.etsi_r),
            int(self.config.etsi_s),
            int(self.config.etsi_u),
            int(self.config.etsi_smooth),
        )
        self._reversal_pos = 0
