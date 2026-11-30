from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class SessionVWMASignalResult:
    """Return the completed-bar VWMA, optional direction, and session-close flag."""

    vwma: float | None
    direction: str | None
    close_session: bool


class SessionVWMASignal:
    """Evaluate the source's daily-reset VWMA and direction gate."""

    def __init__(self, vwma_length: int = 55) -> None:
        if vwma_length <= 0:
            raise ValueError("vwma_length must be positive")
        self.vwma_length = vwma_length
        self._prices: deque[float] = deque(maxlen=vwma_length)
        self._volumes: deque[float] = deque(maxlen=vwma_length)
        self._session_date: date | None = None
        self._bars_since_session = 0
        self._previous_bull: bool | None = None
        self._previous_bear: bool | None = None
        self._last_trade_was_buy = False
        self._last_time: datetime | None = None

    def update(
        self,
        bar_time: datetime,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> SessionVWMASignalResult:
        """Append one completed bar and return the source-equivalent decision."""
        if bar_time.tzinfo is None:
            raise ValueError("bar_time must be timezone-aware")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        if volume < 0:
            raise ValueError("volume must be non-negative")
        utc_time = bar_time.astimezone(timezone.utc)
        if self._last_time is not None and utc_time <= self._last_time:
            raise ValueError("bars must be strictly ordered")

        new_session = self._session_date is not None and utc_time.date() != self._session_date
        if self._session_date is None or new_session:
            self._session_date = utc_time.date()
            self._bars_since_session = 0
        else:
            self._bars_since_session += 1
        if new_session:
            # The source sets both direction flags true, but only this flag is read.
            self._last_trade_was_buy = True

        self._prices.append(close)
        self._volumes.append(volume)
        effective_length = max(1, min(self._bars_since_session, self.vwma_length))
        prices = list(self._prices)[-effective_length:]
        volumes = list(self._volumes)[-effective_length:]
        total_volume = sum(volumes)
        vwma = (
            sum(price * item_volume for price, item_volume in zip(prices, volumes)) / total_volume
            if total_volume > 0
            else None
        )

        bull_condition = vwma is not None and low > vwma
        bear_condition = vwma is not None and high < vwma
        bull_signal = bull_condition and self._previous_bull is False
        bear_signal = bear_condition and self._previous_bear is False
        direction: str | None = None
        if bull_signal and not self._last_trade_was_buy:
            direction = "LONG"
            self._last_trade_was_buy = True
        if bear_signal and self._last_trade_was_buy:
            direction = "SHORT"
            self._last_trade_was_buy = False

        self._previous_bull = bull_condition
        self._previous_bear = bear_condition
        self._last_time = utc_time
        return SessionVWMASignalResult(
            vwma=vwma,
            direction=direction,
            close_session=utc_time.hour == 15 and utc_time.minute == 29,
        )

    def reset(self) -> None:
        """Clear all rolling and direction state."""
        self._prices.clear()
        self._volumes.clear()
        self._session_date = None
        self._bars_since_session = 0
        self._previous_bull = None
        self._previous_bear = None
        self._last_trade_was_buy = False
        self._last_time = None


STRATEGY_SLUG = "session-vwma-dynamic-breakthrough"


class SessionVWMADynamicBreakthroughConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 484104 configuration; source 10% balance sizing maps to leverage x order_fraction."""

    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class SessionVWMADynamicBreakthroughStrategy(Strategy):
    """Trade first full-candle crossings of a daily-reset VWMA.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source reversed with one doubled order; here an opposite
    signal closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a signal bar's
    high/low breaches the percentage from the actual average entry price (rebuilt from the
    cache after a restart), then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SessionVWMADynamicBreakthroughConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal = SessionVWMASignal(vwma_length=int(config.vwma_length))
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        result = self.signal.update(
            datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )
        if not allow_orders:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if result.close_session:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        if result.direction is None or self._has_pending_orders():
            return
        position_side = self._position_side()
        if position_side == result.direction:
            return
        self._submit_entry(result.direction, bar.close.as_double(), reversing=position_side is not None)

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, direction: str, price: float, *, reversing: bool) -> None:
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._flip_or_enter(side, price, opposite_open=reversing)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signal.reset()
        self._exit_pending = False
        self._deferred_entry = None
