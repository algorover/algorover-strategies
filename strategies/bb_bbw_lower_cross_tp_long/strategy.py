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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class BbBbwLowerCrossTpLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 16
    bb_mult: PositiveFloat = 3.0
    bbw_upper: PositiveFloat = 50.0
    bbw_lower: PositiveFloat = 20.0
    take_profit_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30


class BbBbwLowerCrossTpLong(Strategy):
    """BB bandwidth-filtered lower-band cross long with percent take-profit.

    FMZ index 4929 (Bollinger-Band-Breakout-Strategy.md). Pine long on
    ``crossover(close, lower)`` while ``bbw`` is between 20 and 50; exit on
    ``cross(high, upper)`` or ``close < lower``; ``strategy.exit`` limit at
    entry + 8%. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBbwLowerCrossTpLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_high: float | None = None
        self._prev_upper: float | None = None
        self._take_profit_price = 0.0
        self._entry_price = 0.0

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)

        if is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        prior_close = self._prev_close
        prior_lower = self._prev_lower
        prior_high = self._prev_high
        prior_upper = self._prev_upper
        state = self._advance(bar)
        if state is None or prior_close is None or prior_lower is None:
            return
        if prior_high is None or prior_upper is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        upper, lower, bbw = state
        cross_upper = _crossed_over(prior_high, prior_upper, high, upper)

        if is_long and (cross_upper or close < lower):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        if (
            not is_long
            and _crossed_over(prior_close, prior_lower, close, lower)
            and float(self.config.bbw_lower) < bbw < float(self.config.bbw_upper)
        ):
            self._entry_price = close
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct) / 100.0)
            self._enter(close)

    def _bands(self) -> tuple[float, float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        if basis == 0.0:
            return None
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        bbw = (upper - lower) / basis * 1000.0
        return basis, upper, lower, bbw

    def _advance(self, bar: Bar) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        _, upper, lower, bbw = bands
        self._prev_close = close
        self._prev_high = high
        self._prev_lower = lower
        self._prev_upper = upper
        return upper, lower, bbw

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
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
            emit_order_sizing_rejection(strategy_slug='bb-bbw-lower-cross-tp-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-bbw-lower-cross-tp-long', instrument_id=str(self.config.instrument_id),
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
        self._prev_high = None
        self._prev_upper = None
        self._clear_brackets()
