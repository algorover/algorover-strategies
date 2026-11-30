from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class BbAtrRiskRewardBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    risk_reward_ratio: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbAtrRiskRewardBracketFlip(Strategy):
    """BB band breach entries with ATR stop and risk-reward take profit.

    FMZ index 4439 (布林带ATR风险回报比交易策略-Bollinger-Bands-ATR-Risk-Reward-
    Trading-Strategy.md). Long when ``close < lowerBand``; short when ``close >
    upperBand``. Stop at ``close ± atr_stop_mult * ATR``; take profit at
    ``entry + risk * risk_reward_ratio``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-19: advance indicators before pending gate so inflight
    orders do not skip bar updates or bracket exits.
    """

    def __init__(self, config: BbAtrRiskRewardBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length)
        self._atr = _WilderAtr(int(config.atr_length))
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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        upper, lower = bands
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False

        if self._has_pending():
            return

        atr = float(self._atr.value)
        mult = float(self.config.atr_stop_mult)
        rr = float(self.config.risk_reward_ratio)
        long_entry = self.config.allow_long and close < lower
        short_entry = self.config.allow_short and close > upper

        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            stop = close - mult * atr
            risk = close - stop
            self._enter(OrderSide.BUY, close)
            self._stop_price = stop
            self._take_profit_price = close + risk * rr
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            stop = close + mult * atr
            risk = stop - close
            self._enter(OrderSide.SELL, close)
            self._stop_price = stop
            self._take_profit_price = close - risk * rr

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._atr.update(bar.high.as_double(), bar.low.as_double(), close)
        bands = self._bands()
        if bands is None or not self._atr.initialized:
            return None
        _, upper, lower = bands
        if not trade:
            return None
        return upper, lower

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            emit_order_sizing_rejection(strategy_slug='bb-atr-risk-reward-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-atr-risk-reward-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._clear_brackets()
