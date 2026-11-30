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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class BbBreakoutPartialCloseLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    breakout_pct: PositiveFloat = 1.0
    lower_break_pct: PositiveFloat = 5.0
    partial_close_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 30


class BbBreakoutPartialCloseLong(Strategy):
    """BB upper breakout long with basis partial exit and lower-band flush.

    FMZ index 5236 (Adaptive-Bollinger-Bands-Dynamic-Position-Management-Strategy.md).
    Long when ``close > upper * 1.01`` or on hourly bars when ``close > upper`` (Pine
    ``hour_breakout`` on ``period: 1h``). Partial close on every ``crossover(close, basis)``
    uses Pine ``qty=0.1`` of ``qty=0.5`` entry (20%). Full close when
    ``close < lower * 0.95``. Long-only. Source ``period: 1h`` maps to
    ``1-HOUR-LAST-EXTERNAL``.

    Review 2026-08-20: drop one-shot partial flag; Pine has no ``partial_done`` gate.
    """

    def __init__(self, config: BbBreakoutPartialCloseLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._prev_close: float | None = None
        self._prev_basis: float | None = None
        self._entry_qty = 0.0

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

        prior_close = self._prev_close
        prior_basis = self._prev_basis
        state = self._advance(bar, trade=True)
        if state is None or prior_close is None or prior_basis is None:
            return

        close = bar.close.as_double()
        basis, upper, lower = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            if close < lower * (1.0 - float(self.config.lower_break_pct) / 100.0):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade()
                is_long = False
            elif _crossed_over(prior_close, prior_basis, close, basis) and not self._has_pending():
                self._partial_close(float(self.config.partial_close_pct))

        if self._has_pending():
            return

        breakout_level = upper * (1.0 + float(self.config.breakout_pct) / 100.0)
        hour_breakout = close > upper
        buy_signal = close > breakout_level or hour_breakout
        if buy_signal and not self.portfolio.is_net_long(self.config.instrument_id):
            self._enter(close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        basis, upper, lower = bands
        if trade:
            self._prev_close = close
            self._prev_basis = basis
        else:
            self._prev_close = close
            self._prev_basis = basis
        return basis, upper, lower

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_qty = float(quantity)

    def _partial_close(self, qty_percent: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_qty <= 0.0 or self.instrument is None:
            return
        remaining = abs(float(positions[0].quantity))
        raw = min(self._entry_qty * qty_percent / 100.0, remaining)
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _reset_trade(self) -> None:
        self._entry_qty = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
            emit_order_sizing_rejection(strategy_slug='bb-breakout-partial-close-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-breakout-partial-close-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_basis = None
        self._reset_trade()
