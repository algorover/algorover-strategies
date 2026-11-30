from __future__ import annotations

from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import datetime, timedelta, timezone
from math import log10

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class ChoppinessKlineBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.30
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.02

    instrument_id: InstrumentId
    bar_type: BarType
    market_session: str = "0915-1455"
    long_take_profit_pct: PositiveFloat = 5.0
    short_take_profit_pct: PositiveFloat = 5.0
    long_stop_loss_pct: PositiveFloat = 5.0
    short_stop_loss_pct: PositiveFloat = 5.0
    trend_factor: PositiveFloat = 50.0
    oversold: PositiveFloat = 25.0
    overbought: PositiveFloat = 75.0
    length: PositiveInt = 14
    warmup_days: PositiveInt = 2


class ChoppinessKlineBreakthrough(Strategy):
    """Port FMZ 428621 momentum and choppiness signals to two-hour bars.

    The source enters long on a bearish candle with low money flow, and enters
    short on a bullish candle with high money flow. This counterintuitive
    direction is intentional and preserves the Pine conditions exactly.
    Binance session timestamps are interpreted in UTC.
    """

    _SOURCE_BAR_DURATION = timedelta(hours=2)

    def __init__(self, config: ChoppinessKlineBreakthroughConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if not 0.0 < config.oversold < config.overbought < 100.0:
            raise ValueError("thresholds must satisfy 0 < oversold < overbought < 100")
        self._session_start, self._session_end = self._parse_session(config.market_session)
        length = int(config.length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._true_ranges: deque[float] = deque(maxlen=length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._positive_flows: deque[float] = deque(maxlen=length)
        self._negative_flows: deque[float] = deque(maxlen=length)
        self._previous_close: float | None = None
        self._previous_source: float | None = None
        self._previous_volume: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    @staticmethod
    def _parse_session(value: str) -> tuple[int, int]:
        """Return session boundaries as minutes after midnight."""
        try:
            start_text, end_text = value.split("-", maxsplit=1)
            start = int(start_text[:2]) * 60 + int(start_text[2:])
            end = int(end_text[:2]) * 60 + int(end_text[2:])
        except (TypeError, ValueError) as exc:
            raise ValueError("market_session must use HHMM-HHMM") from exc
        if len(start_text) != 4 or len(end_text) != 4 or not (0 <= start < 1440 and 0 <= end < 1440):
            raise ValueError("market_session must use valid HHMM-HHMM times")
        return start, end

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_signal, short_signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return

        if not self._in_session(bar.ts_event):
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            return
        if self._has_pending() or (not long_signal and not short_signal):
            return

        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._set_bracket(close, is_long=True)
            self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._set_bracket(close, is_long=False)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update rolling state and return the current ``(long, short)`` signals."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        source = (high + low + close) / 3.0

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        positive_flow = volume * source if self._previous_source is not None and source > self._previous_source else 0.0
        negative_flow = volume * source if self._previous_source is not None and source < self._previous_source else 0.0
        volume_rising = self._previous_volume is not None and volume > self._previous_volume

        self._true_ranges.append(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._positive_flows.append(positive_flow)
        self._negative_flows.append(negative_flow)
        self._previous_close = close
        self._previous_source = source
        self._previous_volume = volume

        length = int(self.config.length)
        if len(self._true_ranges) < length:
            return False, False
        money_flow = self._money_flow_index()
        choppiness = self._choppiness_index(length)
        if money_flow is None or choppiness is None:
            return False, False

        bearish_candle = close < open_price
        bullish_candle = close > open_price
        trending = choppiness < float(self.config.trend_factor)
        long_signal = bearish_candle and money_flow < float(self.config.oversold) and trending and volume_rising
        short_signal = bullish_candle and money_flow > float(self.config.overbought) and trending and volume_rising
        return long_signal, short_signal

    def _money_flow_index(self) -> float | None:
        upper = sum(self._positive_flows)
        lower = sum(self._negative_flows)
        if upper == 0.0 and lower == 0.0:
            return None
        if lower == 0.0:
            return 100.0
        return 100.0 - 100.0 / (1.0 + upper / lower)

    def _choppiness_index(self, length: int) -> float | None:
        price_range = max(self._highs) - min(self._lows)
        true_range_sum = sum(self._true_ranges)
        if price_range <= 0.0 or true_range_sum <= 0.0 or length <= 1:
            return None
        return 100.0 * log10(true_range_sum / price_range) / log10(length)

    def _in_session(self, ts_event: int) -> bool:
        bar_open = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc) - self._SOURCE_BAR_DURATION
        minute = bar_open.hour * 60 + bar_open.minute
        if self._session_start <= self._session_end:
            return self._session_start <= minute <= self._session_end
        return minute >= self._session_start or minute <= self._session_end

    def _set_bracket(self, price: float, *, is_long: bool) -> None:
        if is_long:
            self._stop_price = price * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)
            self._take_profit_price = price * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
        else:
            self._stop_price = price * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)
            self._take_profit_price = price * (1.0 - float(self.config.short_take_profit_pct) / 100.0)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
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
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="choppiness-kline-breakthrough", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="choppiness-kline-breakthrough", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._true_ranges.clear()
        self._highs.clear()
        self._lows.clear()
        self._positive_flows.clear()
        self._negative_flows.clear()
        self._previous_close = None
        self._previous_source = None
        self._previous_volume = None
        self._clear_brackets()
