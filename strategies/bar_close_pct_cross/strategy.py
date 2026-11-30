from __future__ import annotations

from collections import deque
from datetime import timedelta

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


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def bar_close_state(high: float, low: float, close: float) -> int:
    height = high - low
    if height <= 0.0:
        return 2
    delt = high - close
    if delt > height * 2.0 / 3.0:
        return 1
    if delt > height / 3.0:
        return 2
    return 3


class BarClosePctCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 34
    ema_smooth: PositiveInt = 5
    warmup_days: PositiveInt = 30


class BarClosePctCross(Strategy):
    """EMA-smoothed high/low close-type percentages with rise/fall crossover flips.

    FMZ index 3010 (基于价格动作原理的趋势检测策略Trend-Detection-Strategy-Based-on-Price-Action-Principles.md).
    Executable Pine: ``crossover(rise, fall)`` long, ``crossunder`` short where rise/fall are
    EMA of high-close vs low-close bar-type percentages. Source ``period: 1h`` → used TF
    ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BarClosePctCrossConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._states: deque[int] = deque(maxlen=int(config.lookback))
        self._rise_ema: float | None = None
        self._fall_ema: float | None = None
        self._prev_rise: float | None = None
        self._prev_fall: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        state = bar_close_state(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._states.append(state)
        long_sig = short_sig = False
        length = int(self.config.lookback)
        if len(self._states) >= length:
            states = list(self._states)
            high_pct = sum(1 for s in states if s == 3) / length * 100.0
            low_pct = sum(1 for s in states if s == 1) / length * 100.0
            smooth = int(self.config.ema_smooth)
            prev_rise = self._rise_ema
            prev_fall = self._fall_ema
            rise = ema_next(self._rise_ema, high_pct, smooth)
            fall = ema_next(self._fall_ema, low_pct, smooth)
            self._rise_ema = rise
            self._fall_ema = fall
            if prev_rise is not None and prev_fall is not None:
                long_sig = prev_rise <= prev_fall and rise > fall
                short_sig = prev_rise >= prev_fall and rise < fall
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _entry_quantity(self, price: float):
        assert self.instrument is not None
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bar-close-pct-cross",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bar-close-pct-cross",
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
        self._states.clear()
        self._rise_ema = None
        self._fall_ema = None
        self._prev_rise = None
        self._prev_fall = None
