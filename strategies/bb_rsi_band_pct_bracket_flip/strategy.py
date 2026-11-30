from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbRsiBandPctBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_oversold: float = 30.0
    rsi_overbought: float = 70.0
    enable_stop_loss: bool = True
    enable_take_profit: bool = True
    stop_loss_pct: PositiveFloat = 4.0
    take_profit_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiBandPctBracketFlip(Strategy):
    """BB lower/upper cross with RSI extremes and 4%/8% brackets.

    FMZ index 4497 (布林带精准风险优化策略-Bollinger-Precision-Risk-Optimization-
    Strategy.md). Pine: long on ``ta.crossover(close, lower) and rsi < 30``;
    short on ``ta.crossunder(close, upper) and rsi > 70``. On each signal,
    ``strategy.entry`` plus ``strategy.close`` of the opposite id, then
    ``strategy.exit`` stop/limit at entry close ± 4%/8% (refreshed when the
    same-direction signal fires again). If both brackets are disabled Pine
    closes on the signal bar; defaults keep both enabled. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiBandPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
        buy, sell, close, high, low = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_hit(high, low, long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if self._has_pending():
            return

        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            entered = is_long or self._enter(OrderSide.BUY, close)
            if entered:
                self._set_brackets(close, long=True)
            if not self.config.enable_stop_loss and not self.config.enable_take_profit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
        elif sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            entered = is_short or self._enter(OrderSide.SELL, close)
            if entered:
                self._set_brackets(close, long=False)
            if not self.config.enable_stop_loss and not self.config.enable_take_profit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        buy = sell = False
        if bands is not None:
            _, upper, lower = bands
            if (
                prior_close is not None
                and prior_upper is not None
                and prior_lower is not None
                and self._rsi.initialized
            ):
                rsi = float(self._rsi.value)
                buy = crossed_over(prior_close, prior_lower, close, lower) and rsi < float(
                    self.config.rsi_oversold,
                )
                sell = crossed_under(prior_close, prior_upper, close, upper) and rsi > float(
                    self.config.rsi_overbought,
                )
            self._prev_upper = upper
            self._prev_lower = lower
        self._prev_close = close
        if not trade:
            return False, False, close, high, low
        return buy, sell, close, high, low

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - sl) if self.config.enable_stop_loss else 0.0
            self._take_profit_price = entry * (1.0 + tp) if self.config.enable_take_profit else 0.0
        else:
            self._stop_price = entry * (1.0 + sl) if self.config.enable_stop_loss else 0.0
            self._take_profit_price = entry * (1.0 - tp) if self.config.enable_take_profit else 0.0

    def _bracket_hit(self, high: float, low: float, *, long: bool) -> bool:
        if long:
            if self._stop_price > 0.0 and low <= self._stop_price:
                return True
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                return True
            return False
        if self._stop_price > 0.0 and high >= self._stop_price:
            return True
        if self._take_profit_price > 0.0 and low <= self._take_profit_price:
            return True
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return True
        return False

    def _qty(self, price: float):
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
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-band-pct-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-band-pct-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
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
        self._closes.clear()
        self._rsi.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._clear_brackets()
