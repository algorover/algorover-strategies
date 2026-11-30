from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-b-intelligent-tracking-strategy"


class DualBIntelligentTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    need_long: bool = True
    need_short: bool = True
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bollinger_source: str = "ohlc4"
    use_trend_entry: bool = True
    use_counter_trend_entry: bool = True
    from_year: PositiveInt = 2018
    from_month: PositiveInt = 1
    from_day: PositiveInt = 1
    to_year: PositiveInt = 2100
    to_month: PositiveInt = 12
    to_day: PositiveInt = 31
    show_bands: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class DualBIntelligentTrackingStrategy(Strategy):
    """Bollinger trend and counter-trend entries with asymmetric candle exits.

    This ports FMZ strategy 439240 on its source one-hour bars. Trend entries use
    candle direction inside the bands and the current position average, while
    counter-trend entries trigger at the outer bands. Long positions exit on any
    bullish candle. Short positions exit only on a bearish candle whose body is
    greater than half of the 30-period EMA of candle bodies.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    An opposite entry signal closes the position reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders.
    The added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches
    the percentage from the actual average entry price, independent of the date window,
    then latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    _SUPPORTED_SOURCES = {"ohlc4", "high", "low", "open", "hl2", "hlc3", "hlcc4", "close"}

    def __init__(self, config: DualBIntelligentTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.bollinger_source not in self._SUPPORTED_SOURCES:
            raise ValueError(f"Unsupported Bollinger source: {config.bollinger_source}")
        self._start_date = self._validated_date(
            int(config.from_year), int(config.from_month), int(config.from_day), "from"
        )
        self._end_date = self._validated_date(
            int(config.to_year), int(config.to_month), int(config.to_day), "to"
        )
        if self._start_date > self._end_date:
            raise ValueError("The configured start date must not be after the end date")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources: deque[float] = deque(maxlen=int(config.bb_length))
        self._body_seed: deque[float] = deque(maxlen=30)
        self._body_ema: float | None = None
        self._last_entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validated_date(year: int, month: int, day: int, label: str) -> datetime:
        try:
            return datetime(year, month, day)
        except ValueError as exc:
            raise ValueError(f"Invalid {label} date") from exc

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or not self._in_date_window(bar) or self._has_pending():
            return

        if self._should_exit(
            is_long=is_long,
            is_short=is_short,
            open_price=signal["open"],
            close_price=signal["close"],
            body=signal["body"],
            body_ema=signal["body_ema"],
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        average_price = self._position_average_price()
        long_signal, short_signal = self._entry_signals(
            open_price=signal["open"],
            close_price=signal["close"],
            basis=signal["basis"],
            upper=signal["upper"],
            lower=signal["lower"],
            position_average_price=average_price,
            is_flat=not is_long and not is_short,
            use_trend_entry=bool(self.config.use_trend_entry),
            use_counter_trend_entry=bool(self.config.use_counter_trend_entry),
        )
        if long_signal and bool(self.config.need_long) and not is_long:
            if is_short:
                self._defer_flip(OrderSide.BUY, signal["close"])
                return
            self._enter(OrderSide.BUY, signal["close"])
        elif short_signal and bool(self.config.need_short) and not is_short:
            if is_long:
                self._defer_flip(OrderSide.SELL, signal["close"])
                return
            self._enter(OrderSide.SELL, signal["close"])

    def _defer_flip(self, side: OrderSide, close: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> dict[str, float] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        body = abs(close - open_price)
        body_ema = self._update_body_ema(body)
        self._sources.append(self._source_value(open_price, high, low, close))
        if len(self._sources) < int(self.config.bb_length) or body_ema is None:
            return None
        values = list(self._sources)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((value - basis) ** 2 for value in values) / len(values))
        width = float(self.config.bb_mult) * deviation
        return {
            "open": open_price,
            "close": close,
            "body": body,
            "body_ema": body_ema,
            "basis": basis,
            "upper": basis + width,
            "lower": basis - width,
        }

    def _update_body_ema(self, body: float) -> float | None:
        if self._body_ema is None:
            self._body_seed.append(body)
            if len(self._body_seed) < 30:
                return None
            self._body_ema = sum(self._body_seed) / 30.0
        else:
            self._body_ema += (body - self._body_ema) * (2.0 / 31.0)
        return self._body_ema

    def _source_value(self, open_price: float, high: float, low: float, close: float) -> float:
        source = self.config.bollinger_source
        if source == "open":
            return open_price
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
            return (high + low + close * 2.0) / 4.0
        return (open_price + high + low + close) / 4.0

    @staticmethod
    def _entry_signals(
        *,
        open_price: float,
        close_price: float,
        basis: float,
        upper: float,
        lower: float,
        position_average_price: float,
        is_flat: bool,
        use_trend_entry: bool,
        use_counter_trend_entry: bool,
    ) -> tuple[bool, bool]:
        bearish = close_price < open_price
        bullish = close_price > open_price
        long_trend = (
            bearish
            and basis <= close_price < upper
            and (is_flat or close_price < position_average_price)
            and use_trend_entry
        )
        short_trend = (
            bullish
            and lower < close_price <= basis
            and (is_flat or close_price > position_average_price)
            and use_trend_entry
        )
        long_counter = close_price <= lower and use_counter_trend_entry
        short_counter = close_price >= upper and use_counter_trend_entry
        return long_trend or long_counter, short_trend or short_counter

    @staticmethod
    def _should_exit(
        *,
        is_long: bool,
        is_short: bool,
        open_price: float,
        close_price: float,
        body: float,
        body_ema: float,
    ) -> bool:
        long_exit = is_long and close_price > open_price
        short_exit = is_short and close_price < open_price and body > body_ema / 2.0
        return long_exit or short_exit

    def _in_date_window(self, bar: Bar) -> bool:
        bar_date = datetime.fromtimestamp(bar.ts_event / 1_000_000_000).date()
        return self._start_date.date() <= bar_date <= self._end_date.date()

    def _position_average_price(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            return float(positions[0].avg_px_open)
        return self._last_entry_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        self._last_entry_price = reference_price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._body_seed.clear()
        self._body_ema = None
        self._last_entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
