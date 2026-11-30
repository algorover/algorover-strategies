from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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


@dataclass(frozen=True)
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


class BbTripleCandleBreakoutBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90


class BbTripleCandleBreakoutBracket(Strategy):
    """Three-candle Bollinger breakout with 1:1 bracket exits.

    FMZ index 3370 (Triple-Candlestick-Bollinger-Bands-Breakout-Trend-Following-
    Strategy-with-High-Low-Point-Confirmation.md). Pine: three consecutive closes
    beyond the upper/lower band with bullish/bearish bodies and close in the upper/
    lower half of each range; stop at the earliest bar extreme; take-profit at
    1:1 risk-reward from entry close. Source ``period: 12h`` →
    ``12-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbTripleCandleBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._bars: deque[_Ohlc] = deque(maxlen=3)
        self._uppers: deque[float] = deque(maxlen=3)
        self._lowers: deque[float] = deque(maxlen=3)
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_bracket_from_position(long=is_long)
            if self._bracket_hit(is_long=is_long, high=high, low=low):
                self._reset_bracket()
                return

        if self._has_pending():
            return

        buy_condition, sell_condition = signals
        flat = not is_long and not is_short
        if buy_condition and flat:
            stop = self._bars[0].low
            self._stop_price = stop
            self._target_price = close + (close - stop)
            self._enter(OrderSide.BUY, close)
        elif sell_condition and flat:
            stop = self._bars[0].high
            self._stop_price = stop
            self._target_price = close - (stop - close)
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        if self._basis.value is None or len(self._closes) < int(self.config.bb_length):
            return None
        window = list(self._closes)[-int(self.config.bb_length) :]
        dev = float(self.config.bb_mult) * pstdev(window)
        basis = float(self._basis.value)
        return basis, basis + dev, basis - dev

    @staticmethod
    def _bull_candle(bar: _Ohlc) -> bool:
        mid = (bar.high + bar.low) / 2.0
        return bar.close > bar.open and bar.close > mid

    @staticmethod
    def _bear_candle(bar: _Ohlc) -> bool:
        mid = (bar.high + bar.low) / 2.0
        return bar.close < bar.open and bar.close < mid

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._basis.update_raw(close)
        bands = self._bands()
        if bands is None:
            return None

        _, upper, lower = bands
        ohlc = _Ohlc(
            open=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        self._bars.append(ohlc)
        self._uppers.append(upper)
        self._lowers.append(lower)

        if len(self._bars) < 3:
            return None if trade else None

        b0, b1, b2 = self._bars[0], self._bars[1], self._bars[2]
        u0, u1, u2 = self._uppers[0], self._uppers[1], self._uppers[2]
        l0, l1, l2 = self._lowers[0], self._lowers[1], self._lowers[2]

        buy = (
            b0.close > u0
            and b1.close > u1
            and b2.close > u2
            and self._bull_candle(b0)
            and self._bull_candle(b1)
            and self._bull_candle(b2)
        )
        sell = (
            b0.close < l0
            and b1.close < l1
            and b2.close < l2
            and self._bear_candle(b0)
            and self._bear_candle(b1)
            and self._bear_candle(b2)
        )
        if not trade:
            return None
        return buy, sell

    def _bracket_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._target_price <= 0.0:
            return False
        if is_long:
            hit = low <= self._stop_price or high >= self._target_price
        else:
            hit = high >= self._stop_price or low <= self._target_price
        if hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def _reset_bracket(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._target_price = 0.0

    def _refresh_bracket_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0:
            return
        entry = float(positions[0].avg_px_open)
        self._entry_price = entry
        risk_distance = abs(entry - self._stop_price)
        self._target_price = entry + risk_distance if long else entry - risk_distance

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
                strategy_slug="bb-triple-candle-breakout-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-triple-candle-breakout-bracket",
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
        self._basis.reset()
        self._bars.clear()
        self._uppers.clear()
        self._lowers.clear()
        self._reset_bracket()
