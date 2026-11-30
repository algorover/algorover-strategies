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


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbDynamicTakeProfitRevertFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 14
    bb_mult: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class BbDynamicTakeProfitRevertFlip(Strategy):
    """BB band reclaim with candle color filter and percent take-profit.

    FMZ index 4823 (波林格带动态止盈策略-Dynamic-Take-Profit-Bollinger-Bands-Strategy.md).
    Long on prior-bar ``crossover(close, lower)`` with a bearish prior candle;
    short on prior-bar ``crossunder(close, upper)`` with a bullish prior candle;
    1% take-profit from entry. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbDynamicTakeProfitRevertFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 3)
        self._opens: deque[float] = deque(maxlen=3)
        self._uppers: deque[float] = deque(maxlen=3)
        self._lowers: deque[float] = deque(maxlen=3)
        self._take_profit_price = 0.0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._take_profit_price > 0.0 and high >= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            is_long = False
        elif is_short and self._take_profit_price > 0.0 and low <= self._take_profit_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = 0.0
            is_short = False
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        tp = float(self.config.take_profit_pct) / 100.0
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._take_profit_price = close * (1.0 + tp)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._take_profit_price = close * (1.0 - tp)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        long_sig = short_sig = False
        if bands is not None:
            _, upper, lower = bands
            self._opens.append(open_)
            self._uppers.append(upper)
            self._lowers.append(lower)
            if trade and len(self._lowers) >= 3:
                c1 = self._closes[-2]
                c2 = self._closes[-3]
                o1 = self._opens[-2]
                lower1 = self._lowers[-2]
                lower2 = self._lowers[-3]
                upper1 = self._uppers[-2]
                upper2 = self._uppers[-3]
                long_sig = _crossed_over(c2, lower2, c1, lower1) and c1 < o1
                short_sig = _crossed_under(c2, upper2, c1, upper1) and c1 > o1
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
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
            emit_order_sizing_rejection(strategy_slug='bb-dynamic-take-profit-revert-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-dynamic-take-profit-revert-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._opens.clear()
        self._uppers.clear()
        self._lowers.clear()
        self._take_profit_price = 0.0
