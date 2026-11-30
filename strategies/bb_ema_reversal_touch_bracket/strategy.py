from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbEmaReversalTouchBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 3
    bb_mult: PositiveFloat = 2.0
    ema_length: PositiveInt = 33
    risk_reward: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90


class BbEmaReversalTouchBracket(Strategy):
    """BB band touch reversal with EMA filter and opposing-band take profit.

    FMZ index 3359 (Bollinger-Bands-Trend-Reversal-Strategy.md). Long when low
    touches lower band above EMA with a bullish reversal candle; short when high
    touches upper band below EMA with a bearish reversal candle. Take profit at
    the opposite band (refreshed each bar); stop from Pine risk/reward formula.
    Source ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); lengths
    rescaled 20→3 and 200→33. Pine cash sizing replaced by ``notional_fraction``.

    Changelog 2026-08-14: initial port.
    """

    def __init__(self, config: BbEmaReversalTouchBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._vol_stop: float = 0.0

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        upper, lower, ema = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if high >= upper or (self._vol_stop > 0.0 and low <= self._vol_stop):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._vol_stop = 0.0
                return
        elif is_short:
            if low <= lower or (self._vol_stop > 0.0 and high >= self._vol_stop):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._vol_stop = 0.0
                return

        if self._has_pending():
            return
        if not is_long and not is_short:
            long_entry, short_entry = self._entry_signals(bar, upper, lower, ema)
            if long_entry:
                rr = float(self.config.risk_reward)
                self._vol_stop = (((close / upper - 1.0) * rr + 1.0) * close)
                self._enter(OrderSide.BUY, close)
            elif short_entry:
                rr = float(self.config.risk_reward)
                self._vol_stop = (((close / lower - 1.0) / rr + 1.0) * close)
                self._enter(OrderSide.SELL, close)

        self._store_prev(bar, upper, lower)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length or self._ema.value is None:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * pstdev(window)
        return basis + dev, basis - dev, float(self._ema.value)

    def _entry_signals(
        self,
        bar: Bar,
        upper: float,
        lower: float,
        ema: float,
    ) -> tuple[bool, bool]:
        if (
            self._prev_low is None
            or self._prev_lower is None
            or self._prev_high is None
            or self._prev_upper is None
            or self._prev_open is None
            or self._prev_close is None
        ):
            return False, False
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        entry_long = (
            self._prev_low <= self._prev_lower
            and low <= lower
            and low > ema
        )
        entry_short = (
            self._prev_high >= self._prev_upper
            and high >= upper
            and high < ema
        )
        reverse_long = close > open_ and self._prev_close < self._prev_open
        reverse_short = close < open_ and self._prev_close > self._prev_open
        return reverse_long and entry_long, reverse_short and entry_short

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema.update_raw(close)
        bands = self._bands()
        if bands is None:
            return None
        upper, lower, ema = bands
        if not trade:
            self._store_prev(bar, upper, lower)
            return None
        return upper, lower, ema

    def _store_prev(self, bar: Bar, upper: float | None, lower: float | None) -> None:
        self._prev_open = bar.open.as_double()
        self._prev_close = bar.close.as_double()
        self._prev_low = bar.low.as_double()
        self._prev_high = bar.high.as_double()
        self._prev_upper = upper
        self._prev_lower = lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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
            emit_order_sizing_rejection(strategy_slug='bb-ema-reversal-touch-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ema-reversal-touch-bracket', instrument_id=str(self.config.instrument_id),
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
        self._prev_open = None
        self._prev_close = None
        self._prev_low = None
        self._prev_high = None
        self._prev_lower = None
        self._prev_upper = None
        self._vol_stop = 0.0
