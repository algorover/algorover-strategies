from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._gain_seed: list[float] = []
        self._loss_seed: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._prev is None:
            self._prev = close
            return
        change = close - self._prev
        self._prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) == self._period:
                self._avg_gain = sum(self._gain_seed) / self._period
                self._avg_loss = sum(self._loss_seed) / self._period
                self.initialized = True
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
        if not self.initialized or self._avg_gain is None or self._avg_loss is None:
            return
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 50.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._gain_seed.clear()
        self._loss_seed.clear()
        self._avg_gain = None
        self._avg_loss = None
        self._prev = None
        self.value = 50.0
        self.initialized = False


class AdaptiveMaRsiBbFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 10
    slow_ma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 120


class AdaptiveMaRsiBbFlip(Strategy):
    """SMA crossover plus RSI/Bollinger mean-reversion adaptive flip.

    FMZ index 4133 (多策略自适应市场条件交易系统-Multi-Strategy-Adaptive-Market-Condition-Trading-System.md).
    Buy on fast/slow SMA crossover or close below BB lower with RSI oversold; sell on SMA
    crossunder or close above BB upper with RSI overbought; closes prior long before short.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: AdaptiveMaRsiBbFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if buy_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.BUY, close)
        elif sell_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_risk_state()
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update(close)
        bb_len = int(self.config.bb_length)
        if (
            not self._fast.initialized
            or not self._slow.initialized
            or not self._rsi.initialized
            or len(self._closes) < bb_len
        ):
            return None
        fast = float(self._fast.value)
        slow = float(self._slow.value)
        closes = list(self._closes)
        basis = sum(closes) / bb_len
        stdev = sqrt(sum((c - basis) ** 2 for c in closes) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        buy_sig = False
        sell_sig = False
        if prev_fast is not None and prev_slow is not None:
            trend_buy = prev_fast <= prev_slow and fast > slow
            trend_sell = prev_fast >= prev_slow and fast < slow
            rev_buy = close < lower and self._rsi.value < float(self.config.rsi_oversold)
            rev_sell = close > upper and self._rsi.value > float(self.config.rsi_overbought)
            buy_sig = trend_buy or rev_buy
            sell_sig = trend_sell or rev_sell
        self._prev_fast = fast
        self._prev_slow = slow
        if not trade:
            return None
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-ma-rsi-bb-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-ma-rsi-bb-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._closes.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_risk_state()
