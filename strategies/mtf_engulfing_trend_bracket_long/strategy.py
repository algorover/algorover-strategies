from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-engulfing-trend-bracket-long"

_NY = ZoneInfo("America/New_York")


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _ny_hour_minute(bar: Bar) -> tuple[int, int]:
    dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).astimezone(_NY)
    return dt.hour, dt.minute


def _time_restricted(hour: int, minute: int) -> bool:
    first_45_minutes = hour == 9 and minute < 45
    last_60_minutes = (hour == 15 and minute >= 0) or (hour == 16 and minute < 60)
    return first_45_minutes or last_60_minutes


def _end_of_day(hour: int, minute: int) -> bool:
    return hour == 16 and minute == 0


@dataclass
class _PrevBar:
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    close: float = 0.0
    ready: bool = False


class MtfEngulfingTrendBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    risk_reward: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.03
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.036


class MtfEngulfingTrendBracketLong(Strategy):
    """15m rising close trend plus 1m bullish engulfing with prior-low bracket.

    FMZ index 4089 (Multi-Timeframe-Trend-Recognition-and-Candlestick-Pattern-Trading-Strategy.md).
    Pine: ``trend_15m > trend_15m[1]`` on 15m ``request.security`` and 1m bullish engulfing;
    stop at ``low[1]``, take-profit at ``close + 2 * (close - stop_loss)``; refresh brackets
    on each new engulfing while long; block entries 9:00–9:45 and 15:00–16:00 America/New_York;
    ``strategy.close_all`` at 16:00 NY. Crypto perps keep 24/7 bars but session gates follow Pine.
    Review 2026-08-18: entry stop uses prior-bar ``low[1]`` captured before ``_advance``;
    session filters, EOD flat, and in-position bracket refresh aligned with Pine.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    Bracket and end-of-day exits latch reduce-only closes until actually flat with nothing
    pending. A long without bracket state (restart: the entry prior-bar low is unknown),
    without a strategy position record, or an unexpected short is closed the same way.
    """

    def __init__(self, config: MtfEngulfingTrendBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._prev = _PrevBar()
        self._htf_close = 0.0
        self._prev_htf_close = 0.0
        self._htf_ready = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        hour, minute = _ny_hour_minute(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # Long-only: end of day, a bracket hit, a long without bracket state or strategy
        # position record, or an unexpected short all close through the latch.
        risk_hit = is_short or (is_long and (
            _end_of_day(hour, minute)
            or not self._has_position_record()
            or self._stop_price <= 0.0
            or self._bracket_hit(high=high, low=low)
        ))

        prev_low = self._prev.low if self._prev.ready else 0.0
        enter = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if enter is None or self._has_pending():
            return

        if enter and not _time_restricted(hour, minute):
            close = bar.close.as_double()
            if is_long or self._enter(OrderSide.BUY, close):
                self._set_brackets(entry_close=close, stop_low=prev_low)

    def _advance_htf(self, close: float) -> None:
        if self._htf_ready:
            self._prev_htf_close = self._htf_close
        self._htf_close = close
        self._htf_ready = True

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        bullish_engulfing = False
        if self._prev.ready:
            bullish_engulfing = (
                close > open_px
                and self._prev.open > self._prev.close
                and close > self._prev.open
            )

        uptrend = self._htf_ready and self._prev_htf_close > 0.0 and self._htf_close > self._prev_htf_close
        signal = bullish_engulfing and uptrend

        self._prev = _PrevBar(open=open_px, high=high, low=low, close=close, ready=True)
        if not trade:
            return None
        if not self._htf_ready:
            return False
        return signal

    def _set_brackets(self, *, entry_close: float, stop_low: float) -> None:
        if stop_low <= 0.0:
            return
        self._stop_price = stop_low
        risk = entry_close - stop_low
        if risk > 0.0:
            self._take_profit_price = entry_close + float(self.config.risk_reward) * risk
        else:
            self._take_profit_price = 0.0

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if low <= self._stop_price:
            return True
        return self._take_profit_price > 0.0 and high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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

    def _has_position_record(self) -> bool:
        return bool(self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._prev = _PrevBar()
        self._htf_close = 0.0
        self._prev_htf_close = 0.0
        self._htf_ready = False
        self._clear_brackets()
        self._exit_pending = False
