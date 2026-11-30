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


class BbPrevHlBreakoutBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 960
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60


class BbPrevHlBreakoutBracketFlip(Strategy):
    """Prior-bar high/low breakout when that extreme sits outside BB, 1:1 bracket.

    FMZ index 4511 (布林带高频量化策略结合过高低点突破的多空策略-Bollinger-Bands-High-Frequency-Quantitative-Strategy-Combined-with-High-Low-Breakout-System.md).
    Long when ``crossover(high, high[1])`` and ``high[1] < lowerBB[1]``; short when
    ``crossunder(low, low[1])`` and ``low[1] > upperBB[1]``. Long stop at ``low[1]``,
    target at ``high[1] + (high[1] - low[1])``; short mirrored. New same-side signals
    refresh the bracket.     Source ``period: 2d`` (Binance unsupported) →
    ``1-HOUR-LAST-EXTERNAL``; ``bb_length`` 20 rescaled ×48 to 960.
    2026-08-19 review fix: same-bar bracket check after signal refresh matches Pine
    ``strategy.exit`` on the entry bar. Managed ``order_fraction`` replaces the
    source's account-balance sizing while V3 exposure checks protect every opening order.
    """

    def __init__(self, config: BbPrevHlBreakoutBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_prev_high: float | None = None
        self._prev_prev_low: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
        buy, sell, prev_high, prev_low = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._bracket_hit(long=True, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
        elif is_short and self._bracket_hit(long=False, high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_short = False

        pending = self._has_pending()
        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not self.portfolio.is_net_long(self.config.instrument_id):
                if not pending:
                    self._enter(OrderSide.BUY, close)
            self._set_long_bracket(prev_high, prev_low)
            if self.portfolio.is_net_long(self.config.instrument_id) and self._bracket_hit(
                long=True,
                high=high,
                low=low,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
        if sell:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                if not pending:
                    self._enter(OrderSide.SELL, close)
            self._set_short_bracket(prev_high, prev_low)
            if self.portfolio.is_net_short(self.config.instrument_id) and self._bracket_hit(
                long=False,
                high=high,
                low=low,
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float, float]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_prev_high = self._prev_prev_high
        prev_prev_low = self._prev_prev_low
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower

        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        bands_ready = len(self._closes) >= bb_len
        upper = lower = 0.0
        if bands_ready:
            window = list(self._closes)
            basis = sum(window) / bb_len
            stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
            upper = basis + float(self.config.bb_mult) * stdev
            lower = basis - float(self.config.bb_mult) * stdev

        self._prev_prev_high = prev_high
        self._prev_prev_low = prev_low
        self._prev_high = high
        self._prev_low = low
        if bands_ready:
            self._prev_upper = upper
            self._prev_lower = lower

        buy = sell = False
        if (
            trade
            and bands_ready
            and prev_high is not None
            and prev_low is not None
            and prev_prev_high is not None
            and prev_prev_low is not None
            and prev_upper is not None
            and prev_lower is not None
        ):
            buy = _crossed_over(prev_high, prev_prev_high, high, prev_high) and prev_high < prev_lower
            sell = _crossed_under(prev_low, prev_prev_low, low, prev_low) and prev_low > prev_upper
        return buy, sell, prev_high or 0.0, prev_low or 0.0

    def _set_long_bracket(self, prev_high: float, prev_low: float) -> None:
        if prev_high <= 0.0:
            return
        self._stop_price = prev_low
        self._take_profit_price = prev_high + (prev_high - prev_low)

    def _set_short_bracket(self, prev_high: float, prev_low: float) -> None:
        if prev_low <= 0.0:
            return
        self._stop_price = prev_high
        self._take_profit_price = prev_low - (prev_high - prev_low)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        """Size a new position through the shared V3 exposure contract."""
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
                strategy_slug="bb-prev-hl-breakout-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-prev-hl-breakout-bracket-flip",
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
        self._prev_prev_high = None
        self._prev_prev_low = None
        self._prev_upper = None
        self._prev_lower = None
        self._clear_brackets()
