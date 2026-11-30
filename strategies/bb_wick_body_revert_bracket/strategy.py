from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class BbWickBodyRevertBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    wick_to_body_ratio: PositiveFloat = 1.0
    pivot_length: PositiveInt = 5
    warmup_days: PositiveInt = 90


class BbWickBodyRevertBracket(Strategy):
    """BB wick-to-body reversal with swing stop and opposite-band take profit.

    FMZ index 3345 (Dynamic-Volatility-Trading-Strategy-Based-on-Bollinger-Bands-and-Candlestick-Patterns.md).
    Pine daily signals: lower wick/body ratio at lower band → long; upper wick at upper band → short.
    Exits via opposing Bollinger limit and pivot swing stop. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pine risk-sized qty replaced by ``notional_fraction``; limit
    fill timing approximated with close-based market entries on signal bars.
    """

    def __init__(self, config: BbWickBodyRevertBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._lows: deque[float] = deque(maxlen=int(config.pivot_length) * 2 + 3)
        self._highs: deque[float] = deque(maxlen=int(config.pivot_length) * 2 + 3)
        self._swing_low: float | None = None
        self._swing_high: float | None = None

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
        if signals is None:
            return

        long_entry, short_entry, upper, lower = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if self._swing_low is not None and low <= self._swing_low:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if high >= upper:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if is_short:
            if self._swing_high is not None and high >= self._swing_high:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if low <= lower:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return

        if self._has_pending():
            return
        if long_entry and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        if self._basis.value is None or len(self._closes) < int(self.config.bb_length):
            return None
        window = list(self._closes)[-int(self.config.bb_length) :]
        dev = float(self.config.bb_mult) * pstdev(window)
        basis = float(self._basis.value)
        return basis, basis + dev, basis - dev

    def _update_pivots(self) -> None:
        left = int(self.config.pivot_length)
        right = left
        need = left + right + 1
        if len(self._lows) < need or len(self._highs) < need:
            return
        lows = list(self._lows)
        highs = list(self._highs)
        pivot_idx = len(lows) - right - 1
        window = slice(pivot_idx - left, pivot_idx + right + 1)
        pivot_low = lows[pivot_idx]
        pivot_high = highs[pivot_idx]
        if pivot_low == min(lows[window]):
            self._swing_low = pivot_low
        if pivot_high == max(highs[window]):
            self._swing_high = pivot_high

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._closes.append(close)
        self._lows.append(low)
        self._highs.append(high)
        self._basis.update_raw(close)
        self._update_pivots()
        bands = self._bands()
        if bands is None:
            return None

        _, upper, lower = bands
        body = abs(open_ - close)
        if body <= 0.0:
            long_entry = short_entry = False
        else:
            upper_wick = high - max(open_, close)
            lower_wick = min(open_, close) - low
            ratio = float(self.config.wick_to_body_ratio)
            long_entry = (lower_wick / body >= ratio) and (low < lower)
            short_entry = (upper_wick / body >= ratio) and (high > upper)

        if not trade:
            return None
        return long_entry, short_entry, upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                strategy_slug="bb-wick-body-revert-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-wick-body-revert-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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
        self._lows.clear()
        self._highs.clear()
        self._basis.reset()
        self._swing_low = None
        self._swing_high = None
