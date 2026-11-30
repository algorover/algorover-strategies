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


class BbLowerCrossUpperTouchLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 3
    std_length: PositiveInt = 3
    ub_offset: PositiveFloat = 2.0
    lb_offset: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90


class BbLowerCrossUpperTouchLong(Strategy):
    """Long-only lower-band crossover with sticky upper-band close.

    FMZ index 4491 (布林带突破策略Bollinger-Bands-Breakout-Strategy.md).
    Pine: ``strategy.entry("CALL", long=true)`` on ``crossover(close, lowerBand)``;
    ``strategy.close("CALL")`` when ``close >= upperBand``. Date-window inputs
    default to 2010–2030 and are omitted. Source ``period: 10m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); ``sma_length`` / ``std_length``
    rescaled 20 → round(20 * 10 / 60) = 3. Asymmetric band offsets stay at Pine
    2.0. ``order_fraction`` replaces Pine default qty.
    """

    def __init__(self, config: BbLowerCrossUpperTouchLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(int(config.sma_length), int(config.std_length))
        self._closes: deque[float] = deque(maxlen=window)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_cross, close_long = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if not is_long and long_cross and not self._has_pending():
            self._enter(close)
            is_long = True
        if is_long and close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _bands(self) -> tuple[float, float] | None:
        sma_n = int(self.config.sma_length)
        std_n = int(self.config.std_length)
        if len(self._closes) < max(sma_n, std_n):
            return None
        closes = list(self._closes)
        sma_window = closes[-sma_n:]
        std_window = closes[-std_n:]
        sma = sum(sma_window) / sma_n
        mean = sum(std_window) / std_n
        stdev = sqrt(sum((x - mean) ** 2 for x in std_window) / std_n)
        upper = sma + stdev * float(self.config.ub_offset)
        lower = sma - stdev * float(self.config.lb_offset)
        return upper, lower

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return False, False
        upper, lower = bands
        long_cross = (
            prev_close is not None
            and prev_lower is not None
            and prev_close <= prev_lower
            and close > lower
        )
        self._prev_close = close
        self._prev_lower = lower
        if not trade:
            return False, False
        return long_cross, close >= upper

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
            emit_order_sizing_rejection(strategy_slug='bb-lower-cross-upper-touch-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-lower-cross-upper-touch-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_lower = None
