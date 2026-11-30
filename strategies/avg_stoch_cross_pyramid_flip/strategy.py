from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def sma_from_deque(buf: deque[float]) -> float:
    return sum(buf) / len(buf)


class AvgStochCrossPyramidFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 21
    smooth_k: PositiveInt = 3
    period_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    max_pyramids: PositiveInt = 3
    warmup_days: PositiveInt = 120


class AvgStochCrossPyramidFlip(Strategy):
    """Average stochastic EMA cross with zone gates, pyramiding, and zone exits.

    FMZ index 4529 (平均随机指标交易策略Average-Stochastic-Trading-Strategy.md).
    Pine: ``k=sma(stoch,smoothK)``, ``d=sma(k,periodD)``,
    ``_avg_k=ema(avg(k,d),smoothK)``, ``_avg_d=ema(_avg_k,periodD)``.
    Long on ``crossover(_avg_k,_avg_d)`` with ``_avg_d<20``; short on crossunder
    with ``_avg_d>80``. Close long when ``_avg_d>80``; close short when
    ``_avg_d<20``. ``pyramiding=3``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AvgStochCrossPyramidFlipConfig) -> None:
        super().__init__(config)
        total = float(config.order_fraction) * int(config.max_pyramids)
        if total > float(config.max_total_exposure_fraction):
            raise ValueError(
                "order_fraction * max_pyramids must be <= max_total_exposure_fraction",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        pk = int(config.period_k)
        sk = int(config.smooth_k)
        pd = int(config.period_d)
        self._highs: deque[float] = deque(maxlen=pk)
        self._lows: deque[float] = deque(maxlen=pk)
        self._closes: deque[float] = deque(maxlen=pk)
        self._k_raw: deque[float] = deque(maxlen=sk)
        self._d_raw: deque[float] = deque(maxlen=pd)
        self._avg_k_ema: float | None = None
        self._avg_d_ema: float | None = None
        self._prev_avg_k: float | None = None
        self._prev_avg_d: float | None = None
        self._long_legs = 0
        self._short_legs = 0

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        avg_k = state["avg_k"]
        avg_d = state["avg_d"]
        prev_k = state["prev_avg_k"]
        prev_d = state["prev_avg_d"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and avg_d > float(self.config.overbought):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_legs = 0
            is_long = False
        if is_short and avg_d < float(self.config.oversold):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_legs = 0
            is_short = False

        cross_up = (
            prev_k is not None
            and prev_d is not None
            and prev_k < prev_d
            and avg_k > avg_d
            and avg_d < float(self.config.oversold)
        )
        cross_dn = (
            prev_k is not None
            and prev_d is not None
            and prev_k > prev_d
            and avg_k < avg_d
            and avg_d > float(self.config.overbought)
        )

        if cross_up:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._short_legs = 0
                is_short = False
            if not is_long or self._long_legs < int(self.config.max_pyramids):
                self._enter(OrderSide.BUY, close, include_existing_exposure=is_long)
                if is_long:
                    self._long_legs += 1
                else:
                    self._long_legs = 1
        elif cross_dn:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._long_legs = 0
                is_long = False
            if not is_short or self._short_legs < int(self.config.max_pyramids):
                self._enter(OrderSide.SELL, close, include_existing_exposure=is_short)
                if is_short:
                    self._short_legs += 1
                else:
                    self._short_legs = 1

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        pk = int(self.config.period_k)
        if len(self._closes) < pk:
            return None

        hh = max(self._highs)
        ll = min(self._lows)
        stoch = 100.0 * (close - ll) / (hh - ll) if hh != ll else 50.0
        self._k_raw.append(stoch)
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        k_val = sma_from_deque(self._k_raw)
        self._d_raw.append(k_val)
        if len(self._d_raw) < int(self.config.period_d):
            return None
        d_val = sma_from_deque(self._d_raw)
        mid = (k_val + d_val) / 2.0
        sk = int(self.config.smooth_k)
        pd = int(self.config.period_d)
        self._avg_k_ema = ema_next(self._avg_k_ema, mid, sk)
        if self._avg_k_ema is None:
            return None
        self._avg_d_ema = ema_next(self._avg_d_ema, self._avg_k_ema, pd)
        if self._avg_d_ema is None:
            return None

        prev_avg_k = self._prev_avg_k
        prev_avg_d = self._prev_avg_d
        avg_k = self._avg_k_ema
        avg_d = self._avg_d_ema
        self._prev_avg_k = avg_k
        self._prev_avg_d = avg_d
        if not trade:
            return None
        return {
            "avg_k": avg_k,
            "avg_d": avg_d,
            "prev_avg_k": prev_avg_k,
            "prev_avg_d": prev_avg_d,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(
        self,
        side: OrderSide,
        price: float,
        *,
        include_existing_exposure: bool,
    ) -> None:
        quantity = self._qty(
            price,
            current_gross_exposure=(
                self._current_gross_exposure(price) if include_existing_exposure else 0.0
            ),
        )
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, *, current_gross_exposure: float = 0.0):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=self.config.max_equivalent_leverage,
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="avg_stoch_cross_pyramid_flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="avg_stoch_cross_pyramid_flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _current_gross_exposure(self, price: float) -> float:
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(
            abs(position.quantity.as_double()) * price * multiplier
            for position in positions
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._k_raw.clear()
        self._d_raw.clear()
        self._avg_k_ema = None
        self._avg_d_ema = None
        self._prev_avg_k = None
        self._prev_avg_d = None
        self._long_legs = 0
        self._short_legs = 0
