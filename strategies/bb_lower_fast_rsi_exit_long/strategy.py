from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineRma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._value: float | None = None
        self._count = 0
        self._sum = 0.0

    @property
    def initialized(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float:
        return self._value or 0.0

    def update(self, value: float) -> float | None:
        if self._value is None:
            self._count += 1
            self._sum += value
            if self._count < self._period:
                return None
            self._value = self._sum / self._period
            return self._value
        self._value = (self._value * (self._period - 1) + value) / self._period
        return self._value

    def reset(self) -> None:
        self._value = None
        self._count = 0
        self._sum = 0.0


class BbLowerFastRsiExitLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 40
    bb_mult: PositiveFloat = 2.0
    fast_rsi_length: PositiveInt = 7
    rsi_oversold: PositiveFloat = 30.0
    body_avg_length: PositiveInt = 10
    use_body_filter: bool = False
    use_color_filter: bool = False
    use_rsi_filter: bool = True
    warmup_days: PositiveInt = 90


class BbLowerFastRsiExitLong(Strategy):
    """Bollinger lower-band touch long with fast RSI gate and green-body exit.

    FMZ index 4531 (平滑均线拟合策略Bollinger-Band-Fitting-Strategy.md). Pine
    ``Noro's Wizard``: BB on ``low`` (``sma(low,length) ± mult*stdev(low)``);
    fast RSI(7) Wilder gate ``rsi<30`` when ``usersi``; optional body/color filters
    default off. Long when ``low<lower`` with filters; ``close_all`` on green body
    ``close>open`` with ``nbody>abody/2``. Pine runs entry before exit on the same
    bar. Long-only. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-19: same-bar entry-then-exit order matches Pine ``strategy.entry`` then
    ``strategy.close_all`` on ``exit``.
    """

    def __init__(self, config: BbLowerFastRsiExitLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bl = int(config.bb_length)
        self._lows: deque[float] = deque(maxlen=bl)
        self._bodies: deque[float] = deque(maxlen=int(config.body_avg_length))
        self._fast_up = _PineRma(int(config.fast_rsi_length))
        self._fast_down = _PineRma(int(config.fast_rsi_length))
        self._prev_close: float | None = None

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
        if state["entry"]:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(close)
        if state["exit"] and self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        open_ = bar.open.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        nbody = abs(close - open_)
        self._bodies.append(nbody)
        if self._prev_close is not None:
            change = close - self._prev_close
            self._fast_up.update(max(change, 0.0))
            self._fast_down.update(max(-change, 0.0))
        self._prev_close = close
        self._lows.append(low)
        bl = int(self.config.bb_length)
        if len(self._lows) < bl or len(self._bodies) < int(self.config.body_avg_length):
            return None
        if not self._fast_up.initialized or not self._fast_down.initialized:
            return None

        lows = list(self._lows)
        basis = sum(lows) / bl
        variance = sum((x - basis) ** 2 for x in lows) / bl
        dev = float(self.config.bb_mult) * sqrt(variance)
        lower = basis - dev
        fast_up = self._fast_up.value
        fast_down = self._fast_down.value
        if fast_down == 0.0:
            rsi = 100.0
        elif fast_up == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + fast_up / fast_down)

        abody = sum(self._bodies) / len(self._bodies)
        body_ok = nbody > abody / 2.0 or not self.config.use_body_filter
        color_ok = close < open_ or not self.config.use_color_filter
        rsi_ok = rsi < float(self.config.rsi_oversold) or not self.config.use_rsi_filter
        entry = low < lower and color_ok and body_ok and rsi_ok
        exit_sig = close > open_ and nbody > abody / 2.0
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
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
            emit_order_sizing_rejection(strategy_slug='bb-lower-fast-rsi-exit-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-lower-fast-rsi-exit-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._lows.clear()
        self._bodies.clear()
        self._fast_up.reset()
        self._fast_down.reset()
        self._prev_close = None
