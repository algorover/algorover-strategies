from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbOutsideBarConfirmFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class BbOutsideBarConfirmFlip(Strategy):
    """Full-candle outside BB, next bar close confirms beyond the trigger extreme.

    FMZ index 4498 (布林带精确交叉突破量化策略Bollinger-Bands-Precise-Crossover-
    Quantitative-Strategy.md). Pine: buy trigger when ``high < lower and low <
    lower``; buy when ``buy_trigger[1] and close > high[1]``. Sell trigger when
    ``high > upper and low > upper``; sell when ``sell_trigger[1] and close <
    low[1]``. Opposite ``strategy.entry`` flips. A bounded percent stop and maximum
    holding time provide reduce-only safety exits. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbOutsideBarConfirmFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_buy_trigger = False
        self._prev_sell_trigger = False
        self._entry_price = 0.0
        self._bars_in_position = 0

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
        buy, sell, close = self._advance(bar, trade=True)
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._bars_in_position += 1
            if self._risk_exit_hit(close, is_long=is_long, is_short=is_short):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
                return
        elif self._entry_price > 0.0:
            self._reset_trade()
        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
            self._enter(OrderSide.BUY, close)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        buy = sell = False
        self._closes.append(close)
        bands = self._bands()
        buy_trigger = sell_trigger = False
        if bands is not None:
            _, upper, lower = bands
            buy_trigger = high < lower and low < lower
            sell_trigger = high > upper and low > upper
            if self._prev_high is not None and self._prev_low is not None:
                buy = self._prev_buy_trigger and close > self._prev_high
                sell = self._prev_sell_trigger and close < self._prev_low
        self._prev_high = high
        self._prev_low = low
        self._prev_buy_trigger = buy_trigger
        self._prev_sell_trigger = sell_trigger
        if not trade:
            return False, False, close
        return buy, sell, close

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
            self._entry_price = price
            self._bars_in_position = 0

    def _risk_exit_hit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        stop_hit = (
            (is_long and close <= self._entry_price * (1.0 - stop_fraction))
            or (is_short and close >= self._entry_price * (1.0 + stop_fraction))
        )
        return stop_hit or self._bars_in_position >= int(self.config.max_hold_bars)

    def _reset_trade(self) -> None:
        self._entry_price = 0.0
        self._bars_in_position = 0

    def _qty(self, price: float):
        # Opening orders use current equity plus filled and reserved exposure; exits use the actual position.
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
                strategy_slug="bb-outside-bar-confirm-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-outside-bar-confirm-flip",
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
        self._prev_high = None
        self._prev_low = None
        self._prev_buy_trigger = False
        self._prev_sell_trigger = False
        self._reset_trade()
