from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


@dataclass
class _BarSnap:
    open: float
    high: float
    low: float
    close: float
    upper: float
    lower: float


class BbOutsideCandleRevertBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.5
    signal_window_bars: PositiveInt = 4
    reward_risk_ratio: PositiveFloat = 3.0
    breakeven_risk_multiple: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbOutsideCandleRevertBracket(Strategy):
    """Outside-BB candle reversion with signal-bar brackets and breakeven ratchet.

    FMZ index 3785 (Multi-Timeframe-Bollinger-Band-Breakout-Reversion-Strategy.md).
    Executable Pine: after a bar fully above the upper band, the next completed-bar
    evaluation compares a four-bar rolling low with that signal bar's low; the long
    side is symmetric below the lower band. Thresholds use signal-bar high/low with
    1:3 reward and a breakeven ratchet at 1:2. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine fixed INR risk sizing is replaced by managed
    ``order_fraction`` sizing.
    """

    def __init__(self, config: BbOutsideCandleRevertBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._history: deque[_BarSnap] = deque(maxlen=int(config.signal_window_bars) + 2)
        self._bars_since_outside_upper = 999
        self._bars_since_outside_lower = 999
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_level = 0.0
        self._stop_at_breakeven = False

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_short:
            if not self._stop_at_breakeven and close <= self._breakeven_level:
                self._stop_price = self._entry_price
                self._stop_at_breakeven = True
            if close <= self._take_profit_price or high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trade()
                is_short = False
        elif is_long:
            if not self._stop_at_breakeven and close >= self._breakeven_level:
                self._stop_price = self._entry_price
                self._stop_at_breakeven = True
            if close >= self._take_profit_price or low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trade()
                is_long = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        rr = float(self.config.reward_risk_ratio)
        be_mult = float(self.config.breakeven_risk_multiple)

        if signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            prev = signals["prev"]
            risk = prev.high - prev.low
            if risk <= 0.0:
                return
            self._entry_price = prev.low
            self._stop_price = prev.high
            self._take_profit_price = self._entry_price - risk * rr
            self._breakeven_level = self._entry_price - risk * be_mult
            self._stop_at_breakeven = False
            if not self._enter(OrderSide.SELL, close):
                self._clear_trade()
        elif signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            prev = signals["prev"]
            risk = prev.high - prev.low
            if risk <= 0.0:
                return
            self._entry_price = prev.high
            self._stop_price = prev.low
            self._take_profit_price = self._entry_price + risk * rr
            self._breakeven_level = self._entry_price + risk * be_mult
            self._stop_at_breakeven = False
            if not self._enter(OrderSide.BUY, close):
                self._clear_trade()

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        _, upper, lower = bands
        snap = _BarSnap(open=open_, high=high, low=low, close=close, upper=upper, lower=lower)
        prev = self._history[-1] if self._history else None
        self._history.append(snap)

        outside_upper = False
        outside_lower = False
        if prev is not None:
            outside_upper = (
                prev.close > prev.upper and prev.open > prev.upper and prev.low > prev.upper
            )
            outside_lower = (
                prev.close < prev.lower and prev.open < prev.lower and prev.high < prev.lower
            )

        if outside_upper:
            self._bars_since_outside_upper = 0
        else:
            self._bars_since_outside_upper += 1
        if outside_lower:
            self._bars_since_outside_lower = 0
        else:
            self._bars_since_outside_lower += 1

        if not trade or prev is None or len(self._history) < 2:
            return None

        window = int(self.config.signal_window_bars)
        recent_lows = [b.low for b in list(self._history)[-window:]]
        recent_highs = [b.high for b in list(self._history)[-window:]]
        breaks_low = min(recent_lows) < prev.low and self._bars_since_outside_upper <= window
        breaks_high = max(recent_highs) > prev.high and self._bars_since_outside_lower <= window

        return {
            "short": outside_upper and breaks_low,
            "long": outside_lower and breaks_high,
            "prev": prev,
        }

    def _clear_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._breakeven_level = 0.0
        self._stop_at_breakeven = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            self._clear_trade()
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _qty(self, price: float):
        # Entry sizing counts current-equity, filled, and reserved exposure. Exit
        # orders remain reduce-only and derive quantity from the actual position.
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
                strategy_slug="bb-outside-candle-revert-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-outside-candle-revert-bracket",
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
        self._history.clear()
        self._bars_since_outside_upper = 999
        self._bars_since_outside_lower = 999
        self._clear_trade()
