from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class BhdEmacdPullbackBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 50
    ema_slow: PositiveInt = 200
    emacd_signal: PositiveInt = 50
    rsi_length: PositiveInt = 200
    rsi_threshold: PositiveFloat = 51.0
    bhd_length: PositiveInt = 200
    bhd_mult: PositiveFloat = 2.0
    pullback_bars: PositiveInt = 2
    take_profit_bhd_mult: PositiveFloat = 2.0
    stop_loss_bhd_mult: PositiveFloat = 3.0
    max_total_exposure_fraction: PositiveFloat = 0.3
    warmup_days: PositiveInt = 90


class BhdEmacdPullbackBracketLong(Strategy):
    """Long pullback in EMACD uptrend with BHD-unit bracket exits.

    FMZ index 5519 (追踪趋势获利策略Take-Profit-on-Trend-Strategy.md). Pine long
    when ``rsi200 > 51``, ``hist > 0`` (``hist = emacd - ema(emacd,50)``), and two
    consecutive lower closes; exit when price exceeds entry by ``2 * bhd_unit`` or
    falls ``3 * bhd_unit`` below entry where ``bhd_unit = rma(high-low,200)*2``.
    Long-only. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BhdEmacdPullbackBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._emacd_signal = ExponentialMovingAverage(int(config.emacd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._bhd_rma: float | None = None
        self._closes: deque[float] = deque(maxlen=int(config.pullback_bars) + 2)
        self._entry_price: float | None = None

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        bhd_unit = state["bhd_unit"]
        if is_long and self._entry_price is not None and bhd_unit > 0.0:
            tp = self._entry_price + bhd_unit * float(self.config.take_profit_bhd_mult)
            sl = self._entry_price - bhd_unit * float(self.config.stop_loss_bhd_mult)
            if close > tp or close < sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                return state
        if state["entry"] and not is_long:
            self._enter(OrderSide.BUY, close)
            self._entry_price = close

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        range_val = high - low
        self._bhd_rma = _rma_next(self._bhd_rma, range_val, int(self.config.bhd_length))
        self._closes.append(close)
        if (
            not self._ema_fast.initialized
            or not self._ema_slow.initialized
            or not self._rsi.initialized
            or self._bhd_rma is None
        ):
            return None
        emacd = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._emacd_signal.update_raw(emacd)
        if not self._emacd_signal.initialized:
            return None
        hist = emacd - float(self._emacd_signal.value)
        bhd_unit = self._bhd_rma * float(self.config.bhd_mult)
        rsi_pct = float(self._rsi.value) * 100.0
        entry = (
            rsi_pct > float(self.config.rsi_threshold)
            and hist > 0.0
            and self._all_body_decrease(int(self.config.pullback_bars))
        )
        if not trade:
            return None
        return {"entry": entry, "bhd_unit": bhd_unit}

    def _all_body_decrease(self, n: int) -> bool:
        closes = list(self._closes)
        if len(closes) < n + 1:
            return False
        for i in range(n):
            if closes[-(i + 1)] > closes[-(i + 2)]:
                return False
        return True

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
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bhd-emacd-pullback-bracket-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bhd-emacd-pullback-bracket-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._emacd_signal.reset()
        self._rsi.reset()
        self._bhd_rma = None
        self._closes.clear()
        self._entry_price = None
