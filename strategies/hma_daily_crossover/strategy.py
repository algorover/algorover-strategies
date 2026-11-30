from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import HullMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


_VALID_SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}


def _source_value(source: str, open_: float, high: float, low: float, close: float) -> float:
    """Return the Pine source value for one OHLC record."""
    if source == "open":
        return open_
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "close":
        return close
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + 2.0 * close) / 4.0
    if source == "ohlc4":
        return (open_ + high + low + close) / 4.0
    raise ValueError(f"Unsupported price source: {source}")


def _signal_direction(
    current_hma: float,
    previous_hma: float,
    signal_source: float,
    daily_source: float,
    previous_daily: float,
    prior_daily: float,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` using the original comparisons."""
    long_signal = (
        current_hma > previous_hma
        and signal_source > daily_source
        and previous_daily > prior_daily
        and signal_source > previous_daily
    )
    short_signal = (
        current_hma < previous_hma
        and signal_source < daily_source
        and previous_daily < prior_daily
        and signal_source < previous_daily
    )
    return long_signal, short_signal


def _should_close(open_profit: float, stop_loss: float, target_profit: float) -> bool:
    """Preserve Pine's strict open-profit exit thresholds."""
    return open_profit < stop_loss or open_profit > target_profit


class HmaDailyCrossoverConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hma_period: PositiveInt = 14
    stop_loss_quote: float = -0.05
    target_profit_quote: PositiveFloat = 0.05
    source: str = "open"
    notional_fraction: PositiveFloat = 0.01
    warmup_days: PositiveInt = 4


class HmaDailyCrossover(Strategy):
    """Port the FMZ HMA slope and daily-source comparison strategy.

    The signal HMA uses the configured source on each signal bar. Daily source
    values are built from the same bars in UTC, matching Pine daily security
    values without lookahead. Each qualifying bar submits another one-percent
    equity order, so opposite orders reduce the existing net position naturally.
    """

    def __init__(self, config: HmaDailyCrossoverConfig) -> None:
        super().__init__(config)
        if config.source not in _VALID_SOURCES:
            raise ValueError(f"Unsupported price source: {config.source}")
        if config.stop_loss_quote >= 0.0:
            raise ValueError("stop_loss_quote must be negative")
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hma = HullMovingAverage(config.hma_period)
        self._previous_hma: float | None = None
        self._daily_key: str | None = None
        self._daily_ohlc: tuple[float, float, float, float] | None = None
        self._completed_daily_sources: deque[float] = deque(maxlen=2)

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._update_signal(bar)
        if self._has_pending_orders():
            return

        open_profit = self._open_profit_quote(bar)
        if _should_close(
            open_profit,
            float(self.config.stop_loss_quote),
            float(self.config.target_profit_quote),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        price = bar.close.as_double()
        if long_signal:
            self._submit_unit(OrderSide.BUY, price)
        elif short_signal:
            self._submit_unit(OrderSide.SELL, price)

    def _update_signal(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return ``(long_signal, short_signal)``."""
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signal_source = _source_value(self.config.source, open_, high, low, close)
        daily_source = self._update_daily_source(bar.ts_event, open_, high, low, close)

        self._hma.update_raw(signal_source)
        current_hma = self._hma.value
        previous_hma = self._previous_hma
        self._previous_hma = current_hma
        if (
            previous_hma is None
            or not self._hma.initialized
            or len(self._completed_daily_sources) < 2
        ):
            return False, False

        previous_daily = self._completed_daily_sources[-1]
        prior_daily = self._completed_daily_sources[-2]
        return _signal_direction(
            current_hma,
            previous_hma,
            signal_source,
            daily_source,
            previous_daily,
            prior_daily,
        )

    def _update_daily_source(
        self,
        ts_event: int,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> float:
        """Aggregate UTC daily OHLC and return the current daily source value."""
        day_key = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).date().isoformat()
        if self._daily_key != day_key:
            if self._daily_ohlc is not None:
                self._completed_daily_sources.append(
                    _source_value(self.config.source, *self._daily_ohlc),
                )
            self._daily_key = day_key
            self._daily_ohlc = (open_, high, low, close)
        else:
            assert self._daily_ohlc is not None
            day_open, day_high, day_low, _ = self._daily_ohlc
            self._daily_ohlc = (day_open, max(day_high, high), min(day_low, low), close)
        assert self._daily_ohlc is not None
        return _source_value(self.config.source, *self._daily_ohlc)

    def _open_profit_quote(self, bar: Bar) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return sum(position.unrealized_pnl(bar.close).as_double() for position in positions)

    def _submit_unit(self, side: OrderSide, price: float) -> None:
        quantity = self._unit_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _unit_quantity(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw_quantity = balance.as_double() * float(self.config.notional_fraction) / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hma.reset()
        self._previous_hma = None
        self._daily_key = None
        self._daily_ohlc = None
        self._completed_daily_sources.clear()
