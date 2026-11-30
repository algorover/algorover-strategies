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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class BbUpperRsiShortBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_entry_max: PositiveFloat = 70.0
    rsi_arm_min: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 7.0
    warmup_days: PositiveInt = 90


class BbUpperRsiShortBracket(Strategy):
    """Short-only upper-band crossover with delayed percent brackets.

    FMZ index 4473 (布林带和RSI短线策略Bollinger-Bands-and-RSI-Short-Selling-
    Strategy.md). Executable Pine shorts on ``crossover(close, upper)`` and
    ``RSI < 70`` while flat — not the overview's ``RSI > 70``. The unused
    ``oversold`` input is omitted. Brackets arm later on
    ``crossover(upper, close)`` and ``RSI > 70``. Pine ``strategy.exit`` swaps
    the ``stop``/``limit`` argument names; the port uses the named inputs
    (1% adverse / 7% favorable). TV date gate from 2021-12-01 is omitted.
    Comment mentions 30m/45m; source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbUpperRsiShortBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_armed = False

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
        enter_short, arm_exit = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_short:
            self._refresh_bracket_from_position()
            if arm_exit and not self._exit_armed and self._entry_price > 0.0:
                sl = float(self.config.stop_loss_pct) / 100.0
                tp = float(self.config.take_profit_pct) / 100.0
                self._stop_price = self._entry_price * (1.0 + sl)
                self._take_profit_price = self._entry_price * (1.0 - tp)
                self._exit_armed = True
            if self._exit_armed and self._bracket_hit(high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trade()
                is_short = False

        if self._has_pending():
            return

        if enter_short and not is_short:
            self._enter(close)

    def _bands(self) -> tuple[float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        self._closes.append(close)
        self._rsi.handle_bar(bar)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            return False, False
        upper, _lower = bands
        rsi = float(self._rsi.value)
        self._prev_close = close
        self._prev_upper = upper
        if prev_close is None or prev_upper is None or not trade:
            return False, False
        enter_short = _crossed_over(prev_close, prev_upper, close, upper) and rsi < float(
            self.config.rsi_entry_max
        )
        arm_exit = _crossed_over(prev_upper, prev_close, upper, close) and rsi > float(
            self.config.rsi_arm_min
        )
        return enter_short, arm_exit

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return high >= self._stop_price or low <= self._take_profit_price

    def _refresh_bracket_from_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        self._entry_price = float(positions[0].avg_px_open)
        if self._exit_armed:
            sl = float(self.config.stop_loss_pct) / 100.0
            tp = float(self.config.take_profit_pct) / 100.0
            self._stop_price = self._entry_price * (1.0 + sl)
            self._take_profit_price = self._entry_price * (1.0 - tp)

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._exit_armed = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-rsi-short-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-rsi-short-bracket",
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
        self._clear_trade()
