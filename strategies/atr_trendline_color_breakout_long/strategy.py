from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrTrendlineColorBreakoutLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 120
    atr_multiplier: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 200


class AtrTrendlineColorBreakoutLong(Strategy):
    """ATR channel trendline color-gated breakout entries.

    FMZ index 5395 (趋势突破策略ATR-Trend-Breakout-Strategy.md). Executable Pine
    enters long on ``crossover(close, upper_trend[1])`` when upper trend color is
    red; short breakout symmetric when ``dir`` allows. Default ``dir=1`` → long-only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Pine stop/trail blocks after
    entry are omitted (no ``strategy.exit`` in source). Review 2026-08-21:
    ``barssince(cross(...))`` resets on crossunder too, not crossover-only.
    """

    def __init__(self, config: AtrTrendlineColorBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._upper_trend: float | None = None
        self._lower_trend: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_close: float | None = None
        self._bars_since_upper_cross = 0
        self._bars_since_lower_cross = 0
        self._prev_upper_red = False
        self._prev_lower_green = False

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
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            return
        close = bar.close.as_double()
        if long_sig and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None

        atr_val = float(self._atr.value) * self.config.atr_multiplier
        upper = high + atr_val
        lower = low - atr_val
        if self._upper_trend is not None and self._lower_trend is not None:
            prev_upper = self._upper_trend
            prev_lower = self._lower_trend
            if upper > prev_upper and close < prev_upper:
                upper = prev_upper
            if lower < prev_lower and close > prev_lower:
                lower = prev_lower

        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        if prev_close is not None and prev_upper is not None and prev_lower is not None:
            crossed_upper = (prev_close <= prev_upper and close > prev_upper) or (
                prev_close >= prev_upper and close < prev_upper
            )
            crossed_lower = (prev_close <= prev_lower and close > prev_lower) or (
                prev_close >= prev_lower and close < prev_lower
            )
            if crossed_upper:
                self._bars_since_upper_cross = 0
            else:
                self._bars_since_upper_cross += 1
            if crossed_lower:
                self._bars_since_lower_cross = 0
            else:
                self._bars_since_lower_cross += 1

        upper_red = self._bars_since_upper_cross > self._bars_since_lower_cross
        lower_green = not upper_red

        long_sig = short_sig = False
        if prev_close is not None and prev_upper is not None and prev_lower is not None:
            long_sig = (
                prev_close <= prev_upper
                and close > prev_upper
                and self._prev_upper_red
            )
            short_sig = (
                prev_close <= prev_lower
                and close > prev_lower
                and self._prev_lower_green
            )

        self._prev_upper_red = upper_red
        self._prev_lower_green = lower_green

        self._prev_upper = self._upper_trend
        self._prev_lower = self._lower_trend
        self._upper_trend = upper
        self._lower_trend = lower
        self._prev_close = close

        if not trade:
            return None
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
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError): emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._upper_trend = None
        self._lower_trend = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_close = None
        self._bars_since_upper_cross = 0
        self._bars_since_lower_cross = 0
        self._prev_upper_red = False
        self._prev_lower_green = False
