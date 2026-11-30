from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbIchimokuSrBreakoutPctBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    ichimoku_tenkan: PositiveInt = 9
    ichimoku_kijun: PositiveInt = 26
    ichimoku_senkou: PositiveInt = 52
    sr_lookback: PositiveInt = 14
    profit_target_pct: PositiveFloat = 0.015
    stop_loss_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90


class BbIchimokuSrBreakoutPctBracketFlip(Strategy):
    """Bollinger, Ichimoku cloud, and S/R breakout with percent brackets.

    FMZ index 4287 (Multi-Indicator-Trend-Breakout-Quantitative-Trading-Strategy.md).
    Long when close breaks above upper BB, both Ichimoku spans, and prior highest high;
    short on lower BB, below spans, and prior lowest low. Percent stop 1% and take profit
    1.5% from entry. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbIchimokuSrBreakoutPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._tenkan = ExponentialMovingAverage(int(config.ichimoku_tenkan))
        self._kijun = ExponentialMovingAverage(int(config.ichimoku_kijun))
        self._span_b = ExponentialMovingAverage(int(config.ichimoku_senkou))
        self._highs: deque[float] = deque(maxlen=int(config.sr_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.sr_lookback))
        self._prev_resistance: float | None = None
        self._prev_support: float | None = None
        self._stop_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(close, long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            self._set_brackets(close, long=False)
            self._enter(OrderSide.SELL, close)

    def _hl2(self, high: float, low: float) -> float:
        return (high + low) / 2.0

    def _bb_bands(self) -> tuple[float, float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        if deviation <= 1e-5:
            deviation = 1e-5
        std = float(self.config.bb_std_dev)
        return basis, basis + std * deviation, basis - std * deviation

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.profit_target_pct)
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hl2 = self._hl2(high, low)
        prior_resistance = self._prev_resistance
        prior_support = self._prev_support
        self._closes.append(close)
        self._tenkan.update_raw(hl2)
        self._kijun.update_raw(hl2)
        self._span_b.update_raw(hl2)
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self._prev_resistance = max(self._highs)
            self._prev_support = min(self._lows)
        bands = self._bb_bands()
        if not (
            bands is not None
            and self._tenkan.initialized
            and self._kijun.initialized
            and self._span_b.initialized
            and prior_resistance is not None
            and prior_support is not None
        ):
            return None
        _, upper, lower = bands
        span_a = (float(self._tenkan.value) + float(self._kijun.value)) / 2.0
        span_b = float(self._span_b.value)
        long_sig = close > upper and close > span_a and close > span_b and close > prior_resistance
        short_sig = close < lower and close < span_a and close < span_b and close < prior_support
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
            emit_order_sizing_rejection(strategy_slug='bb-ichimoku-sr-breakout-pct-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-ichimoku-sr-breakout-pct-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_resistance = None
        self._prev_support = None
        self._tenkan.reset()
        self._kijun.reset()
        self._span_b.reset()
        self._clear_brackets()
