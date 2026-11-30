from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "noros-bollinger-tracking-strategy"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class NorosBollingerTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the bar-based FMZ strategy 433588 migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    long_enabled: bool = True
    short_enabled: bool = True
    use_trend_entry: bool = True
    use_counter_trend_entry: bool = True
    max_entries: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00367


class NorosBollingerTrackingStrategy(Strategy):
    """Track Bollinger momentum and reversal signals in both directions.

    Changelog 2026-09-26: Strategy Refactor V3. Each entry leg (at most the
    source's ``max_entries`` same-side entries) is one ``order_fraction`` leg
    sized by the shared managed capital-fraction decision against the Runtime
    exposure snapshot; ``order_fraction`` maps the legacy fixed ``trade_size`` of
    one HYPE at the benchmark-window median close, and the static invariant
    ``order_fraction x max_entries <= max_total_exposure_fraction`` is
    validated. A reversal no longer nets the old position into one order: it
    closes reduce-only first and opens one leg only once flat with nothing
    pending. Added ``stop_loss_pct`` loss exit from the actual average fill on
    completed bars; it, or a position without recorded legs (e.g. after a
    restart), cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: NorosBollingerTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self._sources: deque[float] = deque(maxlen=config.bb_length)
        self._body_seed: deque[float] = deque(maxlen=30)
        self._body_ema: float | None = None
        self._entry_side: OrderSide | None = None
        self._entry_count = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        state = self._update_state(bar)
        if state is None:
            return
        net_position = float(self.portfolio.net_position(self.config.instrument_id))
        is_long = net_position > 0.0
        is_short = net_position < 0.0
        if self._exit_pending or (
            (is_long or is_short)
            and (self._entry_side is None or self._stop_required(bar, 1 if is_long else -1))
        ):
            # Stop breach, or a position without recorded legs (e.g. after a restart).
            self._latch_exit()
            return
        if self._has_pending():
            return

        if not is_long and not is_short:
            self._entry_side = None
            self._entry_count = 0

        source, basis, upper, lower, body_ema = state
        average_price = self._average_entry_price()
        long_signal, short_signal, exit_signal = self._signals(
            open_price=bar.open.as_double(),
            close=bar.close.as_double(),
            source=source,
            basis=basis,
            upper=upper,
            lower=lower,
            body_ema=body_ema,
            position_average=average_price,
            is_long=is_long,
            is_short=is_short,
            long_enabled=self.config.long_enabled,
            short_enabled=self.config.short_enabled,
            use_trend_entry=self.config.use_trend_entry,
            use_counter_trend_entry=self.config.use_counter_trend_entry,
        )

        if exit_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        # The second Pine entry is the effective direction when both signals coincide.
        side = OrderSide.SELL if short_signal else OrderSide.BUY if long_signal else None
        if side is not None:
            self._submit_entry(side, net_position, bar.close.as_double())

    def _update_state(self, bar: Bar) -> tuple[float, float, float, float, float] | None:
        """Update rolling values and return source, basis, bands, and body EMA."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (open_price + high + low + close) / 4.0
        body = abs(close - open_price)

        self._sources.append(source)
        body_ema = self._update_body_ema(body)
        if len(self._sources) < self.config.bb_length or body_ema is None:
            return None

        basis = sum(self._sources) / self.config.bb_length
        variance = sum((value - basis) ** 2 for value in self._sources) / self.config.bb_length
        deviation = self.config.bb_mult * sqrt(variance)
        return source, basis, basis + deviation, basis - deviation, body_ema

    def _update_body_ema(self, body: float) -> float | None:
        """Match Pine EMA initialization with a 30-value SMA seed."""
        if self._body_ema is None:
            self._body_seed.append(body)
            if len(self._body_seed) < 30:
                return None
            self._body_ema = sum(self._body_seed) / 30.0
        else:
            alpha = 2.0 / 31.0
            self._body_ema = alpha * body + (1.0 - alpha) * self._body_ema
        return self._body_ema

    def _average_entry_price(self) -> float | None:
        """Return the net position average price, or None while flat."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity == 0.0:
            return None
        return sum(
            float(position.avg_px_open) * position.quantity.as_double() for position in positions
        ) / total_quantity

    @staticmethod
    def _signals(
        *,
        open_price: float,
        close: float,
        source: float,
        basis: float,
        upper: float,
        lower: float,
        body_ema: float,
        position_average: float | None,
        is_long: bool,
        is_short: bool,
        long_enabled: bool,
        short_enabled: bool,
        use_trend_entry: bool,
        use_counter_trend_entry: bool,
    ) -> tuple[bool, bool, bool]:
        """Return long, short, and exit flags using the FMZ source ordering."""
        is_bearish = close < open_price
        is_bullish = close > open_price
        is_flat = not is_long and not is_short
        trend_long = (
            is_bearish
            and source >= basis
            and source < upper
            and (is_flat or (position_average is not None and close < position_average))
            and use_trend_entry
        )
        trend_short = (
            is_bullish
            and source <= basis
            and source > lower
            and (is_flat or (position_average is not None and close > position_average))
            and use_trend_entry
        )
        counter_long = close <= lower and use_counter_trend_entry
        counter_short = close >= upper and use_counter_trend_entry
        body = abs(close - open_price)
        exit_signal = ((is_long and is_bullish) or (is_short and is_bearish)) and body > body_ema / 2.0
        return (
            long_enabled and (trend_long or counter_long),
            short_enabled and (trend_short or counter_short),
            exit_signal,
        )

    def _submit_entry(self, side: OrderSide, net_position: float, price: float) -> None:
        """Submit one bounded pyramiding leg, or close first for an opposite-side reversal."""
        same_side = (side == OrderSide.BUY and net_position > 0.0) or (
            side == OrderSide.SELL and net_position < 0.0
        )
        if same_side and self._entry_side == side and self._entry_count >= self.config.max_entries:
            return
        if (side == OrderSide.BUY and net_position < 0.0) or (
            side == OrderSide.SELL and net_position > 0.0
        ):
            self._reverse(side, price)
            return
        if not self._submit_leg(side, price):
            return
        if same_side and self._entry_side == side:
            self._entry_count += 1
        else:
            self._entry_side = side
            self._entry_count = 1

    def _submit_leg(self, side: OrderSide, price: float) -> bool:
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

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Deferred reversal leg: opens from flat as the first leg of the new side."""
        if not self._submit_leg(side, price):
            return False
        self._entry_side = side
        self._entry_count = 1
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _stop_required(self, bar: Bar, side: int) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._body_seed.clear()
        self._body_ema = None
        self._entry_side = None
        self._entry_count = 0
        self._exit_pending = False
        self._deferred_entry = None
