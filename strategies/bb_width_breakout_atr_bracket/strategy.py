from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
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


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbWidthBreakoutAtrBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    consolidation_width_ratio: PositiveFloat = 0.5
    atr_length: PositiveInt = 14
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbWidthBreakoutAtrBracket(Strategy):
    """BB width-filtered breakout entries with ATR stop/limit brackets.

    FMZ index 3787 (Multi-Period-Bollinger-Bands-Trend-Breakout-Strategy-with-Volatility-Risk-Control-Model.md).
    Executable Pine: skip entries when band width is below half its SMA; long on
    ``crossover(close, upperBand)``, short on ``crossunder(close, lowerBand)``; ATR(14)
    stop one ATR away and take-profit at ``risk_reward_ratio`` × ATR. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. Opening orders use managed capital-fraction sizing.
    """

    def __init__(self, config: BbWidthBreakoutAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._widths: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._atr = AverageTrueRange(int(config.atr_length))
        self._entry_price = 0.0
        self._risk_distance = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_brackets_from_position(long=is_long)
        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        state = self._advance(bar, trade=True)
        if state is None or self._has_pending() or not self._atr.initialized:
            return
        if state["consolidating"]:
            return

        atr = float(self._atr.value)
        rr = float(self.config.risk_reward_ratio)

        if state["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = close
            self._risk_distance = atr
            self._stop_price = close - atr
            self._take_profit_price = close + atr * rr
            self._enter(OrderSide.BUY, close)
        elif state["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = close
            self._risk_distance = atr
            self._stop_price = close + atr
            self._take_profit_price = close - atr * rr
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        return basis, upper, lower

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(close)
        self._atr.handle_bar(bar)
        bands = self._bands()
        if bands is None:
            return None
        _, upper, lower = bands
        width = upper - lower
        self._widths.append(width)
        consolidating = False
        if len(self._widths) >= int(self.config.bb_length):
            avg_width = sum(self._widths) / len(self._widths)
            consolidating = width < avg_width * float(self.config.consolidation_width_ratio)

        long_sig = short_sig = False
        if trade and prev_close is not None and prev_upper is not None and prev_lower is not None:
            long_sig = _crossed_over(prev_close, prev_upper, close, upper)
            short_sig = _crossed_under(prev_close, prev_lower, close, lower)

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "consolidating": consolidating}

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._risk_distance = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _refresh_brackets_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._risk_distance <= 0.0:
            return
        entry = float(positions[0].avg_px_open)
        self._entry_price = entry
        risk_distance = self._risk_distance
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - risk_distance
            self._take_profit_price = entry + risk_distance * rr
        else:
            self._stop_price = entry + risk_distance
            self._take_profit_price = entry - risk_distance * rr

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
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
                strategy_slug="bb-width-breakout-atr-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-width-breakout-atr-bracket",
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
        self._widths.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._atr.reset()
        self._clear_brackets()
