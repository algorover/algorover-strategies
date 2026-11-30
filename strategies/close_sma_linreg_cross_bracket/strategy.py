from __future__ import annotations

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _pine_linreg_endpoint(closes_newest_first: list[float]) -> float:
    n = len(closes_newest_first)
    if n == 0:
        return 0.0
    sum_x = sum_y = sum_xy = sum_x2 = 0.0
    for i in range(n):
        sum_x += i
        y = closes_newest_first[i]
        sum_y += y
        sum_xy += i * y
        sum_x2 += i * i
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return closes_newest_first[0]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return slope * n + intercept


class CloseSmaLinregCrossBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class CloseSmaLinregCrossBracket(Strategy):
    """Close vs SMA cross with linreg filter and percent exits.

    FMZ index 3584 (Trend-Following-Regression-Trading-Strategy-Based-on-Linear-Regression-and-Moving-Average.md).
    Long on ``crossover(close, sma) and close > regression_line``; short on the symmetric
    crossunder. ``strategy.exit`` ``when`` legs recompute stop/take levels from each bar's
    close (Pine crossover/crossunder vs dynamic pct bands). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine default sizing.
    """

    def __init__(self, config: CloseSmaLinregCrossBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        length = int(config.sma_period)
        self._close_hist: deque[float] = deque(maxlen=length)
        self._prev_close: float | None = None
        self._prev_sma: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._maybe_exit(close, is_long=is_long, is_short=is_short)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _maybe_exit(self, close: float, *, is_long: bool, is_short: bool) -> None:
        prev_close = self._prev_close
        if prev_close is None:
            return
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        stop_level = close * (1.0 - sl_pct)
        take_level = close * (1.0 + tp_pct)
        prev_stop = prev_close * (1.0 - sl_pct)
        prev_take = prev_close * (1.0 + tp_pct)
        if is_long:
            exit_long = (
                prev_close <= prev_stop and close > stop_level
            ) or (
                prev_close <= prev_take and close > take_level
            )
            if exit_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif is_short:
            short_stop = close * (1.0 + sl_pct)
            short_take = close * (1.0 - tp_pct)
            prev_short_stop = prev_close * (1.0 + sl_pct)
            prev_short_take = prev_close * (1.0 - tp_pct)
            exit_short = (
                prev_close >= prev_short_stop and close < short_stop
            ) or (
                prev_close >= prev_short_take and close < short_take
            )
            if exit_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_sma = self._prev_sma
        self._close_hist.append(close)
        self._sma.update_raw(close)
        long_sig = short_sig = False
        length = int(self.config.sma_period)
        if self._sma.initialized and len(self._close_hist) >= length:
            sma_val = float(self._sma.value)
            pine_closes = list(reversed(self._close_hist))
            reg_line = _pine_linreg_endpoint(pine_closes)
            if prev_close is not None and prev_sma is not None:
                long_sig = prev_close <= prev_sma and close > sma_val and close > reg_line
                short_sig = prev_close >= prev_sma and close < sma_val and close < reg_line
            self._prev_sma = sma_val
        self._prev_close = close
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="close-sma-linreg-cross-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-sma-linreg-cross-bracket", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._close_hist.clear()
        self._prev_close = None
        self._prev_sma = None
