from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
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
    n = len(values)
    if n < 1:
        return 0.0
    mean = sum(values) / n
    return (sum((item - mean) ** 2 for item in values) / n) ** 0.5


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbEmaAtrRevertBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ema_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    take_profit_atr: PositiveFloat = 2.0
    stop_loss_atr: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BbEmaAtrRevertBracketFlip(Strategy):
    """Bollinger mean-reversion with EMA50 filter and ATR brackets.

    FMZ index 4568 (强化波林格均值回归量化策略-Enhanced-Bollinger-Mean-Reversion-Quantitative-Strategy.md).
    Long on ``crossover(close, lower)`` while close > EMA50; short on
    ``crossunder(close, upper)`` while close < EMA50. Pine ``strategy.exit`` used
    ``limit=2*atr`` / ``stop=1*atr`` as absolute prices (B-class, far below majors);
    this port freezes take-profit / stop at entry ± 2/1 ATR. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Changelog:
    - 2026-08-19: BB stdev divisor n (Pine ``ta.stdev`` biased estimate), not n-1.
    """

    def __init__(self, config: BbEmaAtrRevertBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._stop_price: float | None = None
        self._take_profit_price: float | None = None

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
        close = bar.close.as_double()
        state = self._advance(bar)
        if state is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        atr = float(state["atr"])
        long_sig = bool(state["long"])
        short_sig = bool(state["short"])
        if (long_sig or short_sig) and not self._has_pending():
            if long_sig:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_bracket()
                if not is_long:
                    self._enter(OrderSide.BUY, close)
                self._arm_bracket(close, long=True, atr=atr)
                is_long, is_short = True, False
            if short_sig:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._clear_bracket()
                if not is_short:
                    self._enter(OrderSide.SELL, close)
                self._arm_bracket(close, long=False, atr=atr)
                is_long, is_short = False, True
        if self._hit_bracket(close, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_bracket()

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        self._closes.append(close)
        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        length = int(self.config.bb_length)
        if len(self._closes) < length or not self._ema.initialized or not self._atr.initialized:
            if len(self._closes) >= length:
                basis = sum(self._closes) / length
                dev = float(self.config.bb_mult) * _population_stdev(list(self._closes))
                self._prev_close = close
                self._prev_upper = basis + dev
                self._prev_lower = basis - dev
            else:
                self._prev_close = close
            return None
        basis = sum(self._closes) / length
        dev = float(self.config.bb_mult) * _population_stdev(list(self._closes))
        upper = basis + dev
        lower = basis - dev
        ema = float(self._ema.value)
        atr = float(self._atr.value)
        long_sig = False
        short_sig = False
        if prev_close is not None and prev_lower is not None and prev_upper is not None:
            long_sig = _crossed_over(prev_close, prev_lower, close, lower) and close > ema
            short_sig = _crossed_under(prev_close, prev_upper, close, upper) and close < ema
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        return {"long": long_sig, "short": short_sig, "atr": atr}

    def _arm_bracket(self, close: float, *, long: bool, atr: float) -> None:
        tp_mult = float(self.config.take_profit_atr)
        sl_mult = float(self.config.stop_loss_atr)
        if long:
            self._take_profit_price = close + tp_mult * atr
            self._stop_price = close - sl_mult * atr
        else:
            self._take_profit_price = close - tp_mult * atr
            self._stop_price = close + sl_mult * atr

    def _clear_bracket(self) -> None:
        self._stop_price = None
        self._take_profit_price = None

    def _hit_bracket(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        sl = self._stop_price
        tp = self._take_profit_price
        if sl is None or tp is None:
            return False
        if is_long and (close >= tp or close <= sl):
            return True
        if is_short and (close <= tp or close >= sl):
            return True
        return False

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
            emit_order_sizing_rejection(strategy_slug='bb-ema-atr-revert-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-atr-revert-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._clear_bracket()
