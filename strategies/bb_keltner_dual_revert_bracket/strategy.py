from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _population_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


class BbKeltnerDualRevertBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_length: PositiveInt = 20
    bollinger_deviation: PositiveFloat = 2.0
    keltner_length: PositiveInt = 20
    atr_multiplier: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbKeltnerDualRevertBracket(Strategy):
    """Bollinger + Keltner dual lower-band long / upper-band short with brackets.

    FMZ index 3177 (基于双通道突破策略-Dual-Channel-Breakout-Strategy.md).
    Pine: long when ``close < lower_bb and close < lower_kc``; short when both
    upper bands breached. BB uses ``sma(stdev(close,n), n)`` per source v4.
    KC uses ``sma(atr(n), n)`` midline. Dollar ``strategy.exit`` profit/loss
    replaced by ``take_profit_pct`` / ``stop_loss_pct``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbKeltnerDualRevertBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = max(int(config.bollinger_length), int(config.keltner_length))
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._stdevs: deque[float] = deque(maxlen=length)
        self._atrs: deque[float] = deque(maxlen=length)
        self._atr = AverageTrueRange(length)
        self._entry_price: float | None = None
        self._take_profit_price: float | None = None
        self._stop_price: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        bands = self._update_indicators(bar)
        if bands is None:
            return

        close = bands["close"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._check_bracket_exits(close, is_long, is_short):
            return
        if self._has_pending():
            return

        buy_sig = close < bands["lower_bb"] and close < bands["lower_kc"]
        sell_sig = close > bands["upper_bb"] and close > bands["upper_kc"]

        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(OrderSide.BUY, close)
        elif sell_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open(OrderSide.SELL, close)

    def _update_indicators(self, bar: Bar) -> dict[str, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
        )
        length = int(self.config.bollinger_length)
        kc_len = int(self.config.keltner_length)
        if len(self._closes) < length or not self._atr.initialized:
            return None

        window = list(self._closes)[-length:]
        basis_bb = sum(window) / length
        stdev = _population_stdev(window)
        self._stdevs.append(stdev)
        if len(self._stdevs) < length:
            return None
        dev_bb = sum(self._stdevs) / len(self._stdevs)
        upper_bb = basis_bb + dev_bb * float(self.config.bollinger_deviation)
        lower_bb = basis_bb - dev_bb * float(self.config.bollinger_deviation)

        kc_window = list(self._closes)[-kc_len:]
        basis_kc = sum(kc_window) / kc_len
        self._atrs.append(float(self._atr.value))
        if len(self._atrs) < kc_len:
            return None
        atr_kc = sum(self._atrs) / len(self._atrs)
        upper_kc = basis_kc + float(self.config.atr_multiplier) * atr_kc
        lower_kc = basis_kc - float(self.config.atr_multiplier) * atr_kc
        return {
            "close": close,
            "upper_bb": upper_bb,
            "lower_bb": lower_bb,
            "upper_kc": upper_kc,
            "lower_kc": lower_kc,
        }

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = price * (1.0 + tp)
            self._stop_price = price * (1.0 - sl)
        else:
            self._take_profit_price = price * (1.0 - tp)
            self._stop_price = price * (1.0 + sl)

    def _check_bracket_exits(self, close: float, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None or self._take_profit_price is None or self._stop_price is None:
            return False
        hit = False
        if is_long:
            hit = close >= self._take_profit_price or close <= self._stop_price
        elif is_short:
            hit = close <= self._take_profit_price or close >= self._stop_price
        if hit:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = None
            self._take_profit_price = None
            self._stop_price = None
            return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug='bb-keltner-dual-revert-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-keltner-dual-revert-bracket', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._stdevs.clear()
        self._atrs.clear()
        self._atr.reset()
        self._entry_price = None
        self._take_profit_price = None
        self._stop_price = None
