from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy



STRATEGY_SLUG = "tv-heikin-ashi-psar-2811"


@dataclass(frozen=True)
class _SignalUpdate:
    psar: float | None
    trend_direction: int
    reversal: int


class _TvTvHeikinAshiPsar2811Signal:
    """Reproduce the source's recursive Heikin-Ashi and PSAR calculations."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        if start <= 0.0 or increment <= 0.0 or maximum < start:
            raise ValueError("PSAR parameters require start > 0, increment > 0, and maximum >= start")
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.reset()

    def update(self, open_: float, high: float, low: float, close: float) -> _SignalUpdate:
        ha_close = (open_ + high + low + close) / 4.0
        if self._bars == 0:
            ha_open = (open_ + close) / 2.0
            self._previous_ha_open = ha_open
            self._previous_ha_close = ha_close
            self._previous_ha_high = max(high, ha_open, ha_close)
            self._previous_ha_low = min(low, ha_open, ha_close)
            self._bars = 1
            return _SignalUpdate(None, 0, 0)

        assert self._previous_ha_open is not None
        assert self._previous_ha_close is not None
        assert self._previous_ha_high is not None
        assert self._previous_ha_low is not None
        ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)

        if self._bars == 1:
            trend_direction = 1 if self._previous_ha_close > self._previous_ha_open else -1
            acceleration = self._start
            extreme = ha_high if trend_direction == 1 else ha_low
            psar = self._previous_ha_low if trend_direction == 1 else self._previous_ha_high
            reversal = 0
        else:
            assert self._psar is not None
            assert self._extreme is not None
            assert self._acceleration is not None
            long_to_short = self._trend_direction == 1 and ha_close <= self._psar
            short_to_long = self._trend_direction == -1 and ha_close >= self._psar
            reversal = -1 if long_to_short else 1 if short_to_long else 0
            trend_direction = reversal or self._trend_direction
            trend_change = reversal != 0

            if trend_change:
                acceleration = self._start
            elif (trend_direction == 1 and ha_high > self._extreme) or (
                trend_direction == -1 and low < self._extreme
            ):
                acceleration = min(self._maximum, self._acceleration + self._increment)
            else:
                acceleration = self._acceleration

            if trend_change:
                extreme = ha_high if trend_direction == 1 else ha_low
                psar = self._extreme
            elif trend_direction == 1:
                extreme = max(self._extreme, ha_high)
                psar = self._psar + acceleration * (extreme - self._psar)
            else:
                extreme = min(self._extreme, ha_low)
                psar = self._psar - acceleration * (self._psar - extreme)

        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close
        self._previous_ha_high = ha_high
        self._previous_ha_low = ha_low
        self._psar = psar
        self._extreme = extreme
        self._acceleration = acceleration
        self._trend_direction = trend_direction
        self._bars += 1
        return _SignalUpdate(psar, trend_direction, reversal)

    def reset(self) -> None:
        self._bars = 0
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self._previous_ha_high: float | None = None
        self._previous_ha_low: float | None = None
        self._psar: float | None = None
        self._extreme: float | None = None
        self._acceleration: float | None = None
        self._trend_direction = 0


class TvTvTvTvHeikinAshiPsar28112811Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    start_year: PositiveInt = 2018
    start_month: PositiveInt = 1
    start_day: PositiveInt = 1
    end_year: PositiveInt = 2100
    end_month: PositiveInt = 1
    end_day: PositiveInt = 1
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class TvTvHeikinAshiPsar2811(Strategy):
    """Trade Heikin-Ashi close reversals across the source PSAR value.

    source strategy 426489 enters long when a short PSAR trend reverses and enters
    short when a long PSAR trend reverses. Opposite entries reverse the current
    net position. The source uses two-hour bars and has no stop-loss or
    take-profit orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1-unit quantity maps to ``order_fraction``).
    A reversal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: TvTvTvTvHeikinAshiPsar28112811Config) -> None:
        super().__init__(config)
        if config.sar_maximum < config.sar_start:
            raise ValueError("sar_maximum must be greater than or equal to sar_start")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _TvTvHeikinAshiPsar2811Signal(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        try:
            start = datetime(config.start_year, config.start_month, config.start_day, tzinfo=timezone.utc)
            end = datetime(config.end_year, config.end_month, config.end_day, tzinfo=timezone.utc)
        except ValueError as exc:
            raise ValueError("The configured trading date is invalid") from exc
        if end < start:
            raise ValueError("The trading end date must not precede the start date")
        self._start_ns = int(start.timestamp() * 1_000_000_000)
        self._end_ns = int(end.timestamp() * 1_000_000_000)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        update = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if (
            update.reversal == 0
            or not self._start_ns <= bar.ts_event <= self._end_ns
            or self._has_pending()
        ):
            return
        side = OrderSide.BUY if update.reversal == 1 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar) -> _SignalUpdate:
        return self._signal.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
