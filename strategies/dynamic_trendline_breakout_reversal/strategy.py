from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


RiskAction = Literal["hold", "close", "reverse"]


def _pine_linreg_endpoint(closes_oldest_first: list[float]) -> float:
    """Return the current-bar endpoint produced by Pine ``ta.linreg(..., 0)``."""
    length = len(closes_oldest_first)
    if length == 0:
        raise ValueError("At least one close is required")
    if length == 1:
        return closes_oldest_first[0]

    sum_x = float(length * (length - 1) // 2)
    sum_x2 = float(length * (length - 1) * (2 * length - 1) // 6)
    sum_y = sum(closes_oldest_first)
    sum_xy = sum(index * close for index, close in enumerate(closes_oldest_first))
    denominator = length * sum_x2 - sum_x * sum_x
    slope = (length * sum_xy - sum_x * sum_y) / denominator
    intercept = (sum_y - slope * sum_x) / length
    return intercept + slope * (length - 1)


def _breakout_signals(close: float, regression: float, threshold_pct: float) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` using the FMZ percentage bands."""
    threshold = threshold_pct / 100.0
    return (
        close > regression * (1.0 + threshold),
        close < regression * (1.0 - threshold),
    )


def _risk_action(
    *,
    side: OrderSide,
    entry_price: float,
    high: float,
    low: float,
    close: float,
    stop_loss_pct: float,
    take_profit_pct: float,
) -> RiskAction:
    """Map one completed bar to the FMZ exit or stop-triggered reversal action."""
    stop_fraction = stop_loss_pct / 100.0
    take_fraction = take_profit_pct / 100.0
    if side == OrderSide.BUY:
        stop = entry_price * (1.0 - stop_fraction)
        take = entry_price * (1.0 + take_fraction)
        if close < stop:
            return "reverse"
        if low <= stop or high >= take:
            return "close"
        return "hold"

    stop = entry_price * (1.0 + stop_fraction)
    take = entry_price * (1.0 - take_fraction)
    if close > stop:
        return "reverse"
    if high >= stop or low <= take:
        return "close"
    return "hold"


class DynamicTrendlineBreakoutReversalConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 10.0
    multiplier: PositiveInt = 2
    length: PositiveInt = 20
    breakout_threshold_pct: PositiveFloat = 1.0
    base_quantity: PositiveFloat = 1.0
    max_quantity: PositiveFloat = 1_000_000_000_000.0
    warmup_days: PositiveInt = 20


class DynamicTrendlineBreakoutReversal(Strategy):
    """Daily linear-regression breakout with percent exits and stop reversal.

    This is a native bar-based port of FMZ strategy 476245. A flat strategy enters
    long or short when the close is beyond the configured regression band. A stop
    close reverses at ``multiplier`` times the prior quantity, capped by
    ``max_quantity``; a take-profit close returns the strategy to flat.
    """

    def __init__(self, config: DynamicTrendlineBreakoutReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._entry_price: float | None = None
        self._active_quantity: float | None = None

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
        if bar.bar_type != self.signal_bar_type or self.instrument is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        self._sync_position_state(is_open=is_long or is_short)
        if (is_long or is_short) and self._entry_price is not None:
            side = OrderSide.BUY if is_long else OrderSide.SELL
            action = _risk_action(
                side=side,
                entry_price=self._entry_price,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
                stop_loss_pct=float(self.config.stop_loss_pct),
                take_profit_pct=float(self.config.take_profit_pct),
            )
            if action == "reverse":
                self._reverse(side, bar.close.as_double())
                self._advance(bar, trade=False)
                return
            if action == "close":
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = None
                self._active_quantity = None
                self._advance(bar, trade=False)
                return

        long_signal, short_signal = self._advance(bar, trade=True)
        if is_long or is_short:
            return
        if long_signal:
            self._enter(OrderSide.BUY, float(self.config.base_quantity), bar.close.as_double())
        elif short_signal:
            self._enter(OrderSide.SELL, float(self.config.base_quantity), bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._closes.append(bar.close.as_double())
        if not trade or len(self._closes) < int(self.config.length):
            return False, False
        close = bar.close.as_double()
        regression = _pine_linreg_endpoint(list(self._closes))
        return _breakout_signals(close, regression, float(self.config.breakout_threshold_pct))

    def _reverse(self, current_side: OrderSide, close: float) -> None:
        current_quantity = self._active_quantity or float(self.config.base_quantity)
        reverse_quantity = min(
            current_quantity * int(self.config.multiplier),
            float(self.config.max_quantity),
        )
        reverse_side = OrderSide.SELL if current_side == OrderSide.BUY else OrderSide.BUY
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(reverse_side, reverse_quantity, close)

    def _enter(self, side: OrderSide, quantity: float, reference_price: float) -> None:
        assert self.instrument is not None
        try:
            normalized_quantity = self.instrument.make_qty(quantity, round_down=True)
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=normalized_quantity,
            ),
        )
        self._entry_price = reference_price
        self._active_quantity = normalized_quantity.as_double()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _sync_position_state(self, *, is_open: bool) -> None:
        """Refresh average entry price and quantity from the engine's filled position."""
        if not is_open:
            self._entry_price = None
            self._active_quantity = None
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        self._entry_price = float(position.avg_px_open)
        self._active_quantity = position.quantity.as_double()

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._entry_price = None
        self._active_quantity = None
