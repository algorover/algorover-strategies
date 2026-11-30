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


class BbRsiDcaBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.5
    rsi_length: PositiveInt = 14
    rsi_buy_level: float = 25.0
    rsi_sell_level: float = 75.0
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiDcaBracketFlip(Strategy):
    """BB touch with RSI extremes; long/short flip and close-based take profit.

    FMZ index 3333 (Dynamic-Cost-Averaging-Strategy-System-Based-on-Bollinger-Bands-
    and-RSI.md). Executable Pine: long when ``rsi < 25 and close <= lower``; short when
    ``rsi > 75 and close >= upper``; each bar refreshes ``strategy.exit`` limit at
    ``close * (1 ± takeProfitPercentage/100)``. Pine DCA equity sizing and profit labels
    are display-only — orders use ``notional_fraction``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Review 2026-08-14: take-profit limit is refreshed at
    each bar close and checked on the next bar (Pine ``strategy.exit`` semantics).
    """

    def __init__(self, config: BbRsiDcaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._active_tp_limit = 0.0
        self._active_stop_limit = 0.0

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and self._active_stop_limit > 0.0 and low <= self._active_stop_limit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._active_tp_limit = 0.0
            self._active_stop_limit = 0.0
        elif is_short and self._active_stop_limit > 0.0 and high >= self._active_stop_limit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._active_tp_limit = 0.0
            self._active_stop_limit = 0.0
        elif is_long and self._active_tp_limit > 0.0 and high >= self._active_tp_limit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            self._active_tp_limit = 0.0
            self._active_stop_limit = 0.0
        elif is_short and self._active_tp_limit > 0.0 and low <= self._active_tp_limit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            self._active_tp_limit = 0.0
            self._active_stop_limit = 0.0
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signals["buy"]:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif signals["sell"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
        tp = float(self.config.take_profit_pct) / 100.0
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._active_tp_limit = close * (1.0 + tp)
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._active_tp_limit = close * (1.0 - tp)
        else:
            self._active_tp_limit = 0.0

    def _bands(self) -> tuple[float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            return None
        upper, lower = bands
        rsi = float(self._rsi.value)
        buy = rsi < float(self.config.rsi_buy_level) and close <= lower
        sell = rsi > float(self.config.rsi_sell_level) and close >= upper
        if not trade:
            return None
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        stop = float(self.config.stop_loss_pct) / 100.0
        self._active_stop_limit = price * (1.0 - stop if side == OrderSide.BUY else 1.0 + stop)
        return True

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
                strategy_slug="bb-rsi-dca-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-dca-bracket-flip",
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
        self._active_tp_limit = 0.0
        self._active_stop_limit = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._active_tp_limit = 0.0
        self._active_stop_limit = 0.0
