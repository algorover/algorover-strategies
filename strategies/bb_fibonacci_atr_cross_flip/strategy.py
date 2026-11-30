from __future__ import annotations

from collections import deque
from datetime import timedelta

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


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class BbFibonacciAtrCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    fibo_ratio_1: PositiveFloat = 1.618
    fibo_ratio_2: PositiveFloat = 2.618
    fibo_ratio_3: PositiveFloat = 4.236
    fibo_buy_level: int = 1
    fibo_sell_level: int = 1
    fibo_buy_reverse: bool = False
    fibo_sell_reverse: bool = False
    warmup_days: PositiveInt = 30


class BbFibonacciAtrCrossFlip(Strategy):
    """SMA±ATR×Fibonacci band touch long/short flips.

    FMZ index 3343 (Bollinger-Bands-Fibonacci-Retracement-Trading-Strategy.md).
    Bands use ``sma ± atr * fibo_ratio`` (Pine v4 source). Long when bar spans
    ``targetBuy``; short when bar spans ``targetSell``. Default selects Fibo 1
    (upper1 / lower1). Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: initial port.
    Changelog 2026-08-14: same-bar buy+sell spans match Pine entry order (not elif).
    """

    def __init__(self, config: BbFibonacciAtrCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.fibo_buy_level not in (1, 2, 3) or config.fibo_sell_level not in (1, 2, 3):
            raise ValueError("fibo buy/sell level must be 1, 2, or 3")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.length)
        self._closes: deque[float] = deque(maxlen=length)
        self._atr = WilderAtr(length)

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
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        buy_sig, sell_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
            is_long = True
            is_short = False
        if sell_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _band_levels(self, sma: float, atr: float) -> tuple[float, float, float, float, float, float]:
        r1 = atr * float(self.config.fibo_ratio_1)
        r2 = atr * float(self.config.fibo_ratio_2)
        r3 = atr * float(self.config.fibo_ratio_3)
        upper1 = sma + r1
        upper2 = sma + r2
        upper3 = sma + r3
        lower1 = sma - r1
        lower2 = sma - r2
        lower3 = sma - r3
        return upper1, upper2, upper3, lower1, lower2, lower3

    def _select_level(
        self,
        level: int,
        *,
        upper1: float,
        upper2: float,
        upper3: float,
        lower1: float,
        lower2: float,
        lower3: float,
        reverse: bool,
        for_buy: bool,
    ) -> float:
        if for_buy:
            target = upper1 if level == 1 else upper2 if level == 2 else upper3
            if reverse:
                target = lower1 if level == 1 else lower2 if level == 2 else lower3
            return target
        target = lower1 if level == 1 else lower2 if level == 2 else lower3
        if reverse:
            target = upper1 if level == 1 else upper2 if level == 2 else upper3
        return target

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        atr = self._atr.update(high, low, close)
        length = int(self.config.length)
        if len(self._closes) < length or atr is None or not self._atr.initialized:
            return None

        sma = sum(self._closes) / length
        upper1, upper2, upper3, lower1, lower2, lower3 = self._band_levels(sma, atr)
        target_buy = self._select_level(
            int(self.config.fibo_buy_level),
            upper1=upper1,
            upper2=upper2,
            upper3=upper3,
            lower1=lower1,
            lower2=lower2,
            lower3=lower3,
            reverse=self.config.fibo_buy_reverse,
            for_buy=True,
        )
        target_sell = self._select_level(
            int(self.config.fibo_sell_level),
            upper1=upper1,
            upper2=upper2,
            upper3=upper3,
            lower1=lower1,
            lower2=lower2,
            lower3=lower3,
            reverse=self.config.fibo_sell_reverse,
            for_buy=False,
        )
        buy_sig = low < target_buy and high > target_buy
        sell_sig = low < target_sell and high > target_sell
        if not trade:
            return None
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
            emit_order_sizing_rejection(strategy_slug='bb-fibonacci-atr-cross-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-fibonacci-atr-cross-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
