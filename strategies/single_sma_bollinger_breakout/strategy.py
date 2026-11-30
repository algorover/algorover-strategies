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

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "single-sma-bollinger-breakout"


def _crossed_over(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    return previous_value <= previous_level and value > level


def _crossed_under(previous_value: float, previous_level: float, value: float, level: float) -> bool:
    return previous_value >= previous_level and value < level


class SingleSmaBollingerBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 90
    band_multiplier: PositiveFloat = 0.9
    take_profit_ticks: int = 0
    stop_loss_ticks: int = 0
    trailing_stop_ticks: int = 0
    trailing_offset_ticks: int = 0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SingleSmaBollingerBreakout(Strategy):
    """Trade Bollinger breakouts confirmed by the direction of one SMA.

    The signal logic ports FMZ strategy 436238. A close crossing the upper band
    opens or reverses long when the current SMA exceeds each of its previous five
    values. The mirrored rule opens or reverses short. The four source exit inputs
    default to zero and therefore remain disabled in the recommended preset.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite breakout closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat with
    no pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar's high/low breaches the percentage from the actual
    average entry price (rebuilt from the cache after a restart), then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SingleSmaBollingerBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for name in (
            "take_profit_ticks",
            "stop_loss_ticks",
            "trailing_stop_ticks",
            "trailing_offset_ticks",
        ):
            if getattr(config, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.sma_period))
        self._sma_values: deque[float] = deque(maxlen=5)
        self._previous_close: float | None = None
        self._previous_sma: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._entry_reference: float | None = None
        self._entry_side: OrderSide | None = None
        self._exit_armed = False
        self._trail_extreme: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and (
            self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
            or self._exit_should_close(bar)
        )
        if self._exit_pending or stop_hit:
            self._clear_exit_state()
            if self._latch_exit(in_position):
                # Keep the band history current while the exit completes.
                self._advance(bar.close.as_double(), trade=False)
                return
            is_long = is_short = False
        signals = self._advance(bar.close.as_double(), trade=True)
        if signals is None or self._has_pending():
            return
        if signals["cross_mid"] and self._has_configured_exit():
            if is_long:
                self._entry_side = OrderSide.BUY
                self._exit_armed = True
            elif is_short:
                self._entry_side = OrderSide.SELL
                self._exit_armed = True
        if signals["long"]:
            self._reverse_to(OrderSide.BUY, bar.close.as_double(), is_long=is_long, is_short=is_short)
        elif signals["short"]:
            self._reverse_to(OrderSide.SELL, bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _advance(self, close: float, *, trade: bool) -> dict[str, bool] | None:
        previous_close = self._previous_close
        previous_sma = self._previous_sma
        previous_upper = self._previous_upper
        previous_lower = self._previous_lower
        self._closes.append(close)
        if len(self._closes) < int(self.config.sma_period):
            self._previous_close = close
            return None

        values = list(self._closes)
        sma = sum(values) / len(values)
        variance = sum((value - sma) ** 2 for value in values) / len(values)
        band = sqrt(variance) * float(self.config.band_multiplier)
        upper = sma + band
        lower = sma - band
        prior_sma_values = list(self._sma_values)
        rising = len(prior_sma_values) == 5 and all(sma > value for value in prior_sma_values)
        falling = len(prior_sma_values) == 5 and all(sma < value for value in prior_sma_values)

        long_signal = False
        short_signal = False
        cross_mid = False
        if previous_close is not None and previous_upper is not None and previous_lower is not None:
            long_signal = _crossed_over(previous_close, previous_upper, close, upper) and rising
            short_signal = _crossed_under(previous_close, previous_lower, close, lower) and falling
        if previous_close is not None and previous_sma is not None:
            cross_mid = _crossed_over(previous_close, previous_sma, close, sma) or _crossed_under(
                previous_close,
                previous_sma,
                close,
                sma,
            )

        self._sma_values.append(sma)
        self._previous_close = close
        self._previous_sma = sma
        self._previous_upper = upper
        self._previous_lower = lower
        if not trade:
            return None
        return {"long": long_signal, "short": short_signal, "cross_mid": cross_mid}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _reverse_to(self, side: OrderSide, price: float, *, is_long: bool, is_short: bool) -> None:
        already_positioned = is_long if side == OrderSide.BUY else is_short
        if already_positioned:
            return
        if is_long or is_short:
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


    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._entry_reference = price
        self._entry_side = side
        self._exit_armed = False
        self._trail_extreme = None

    def _has_configured_exit(self) -> bool:
        return any(
            value >= 1
            for value in (
                self.config.take_profit_ticks,
                self.config.stop_loss_ticks,
                self.config.trailing_stop_ticks,
                self.config.trailing_offset_ticks,
            )
        )

    def _exit_should_close(self, bar: Bar) -> bool:
        if not self._exit_armed or self._entry_reference is None or self._entry_side is None:
            return False
        tick_size = self.instrument.price_increment.as_double() if self.instrument is not None else 0.0
        if tick_size <= 0.0:
            return False
        entry = self._entry_reference
        high = bar.high.as_double()
        low = bar.low.as_double()
        direction = 1.0 if self._entry_side == OrderSide.BUY else -1.0
        favorable = high if direction > 0 else low
        adverse = low if direction > 0 else high

        if self.config.take_profit_ticks >= 1:
            target = entry + direction * self.config.take_profit_ticks * tick_size
            if (direction > 0 and favorable >= target) or (direction < 0 and favorable <= target):
                return True
        if self.config.stop_loss_ticks >= 1:
            stop = entry - direction * self.config.stop_loss_ticks * tick_size
            if (direction > 0 and adverse <= stop) or (direction < 0 and adverse >= stop):
                return True

        if self.config.trailing_stop_ticks >= 1 and self.config.trailing_offset_ticks >= 1:
            activation = entry + direction * self.config.trailing_stop_ticks * tick_size
            activated = (direction > 0 and favorable >= activation) or (
                direction < 0 and favorable <= activation
            )
            if activated:
                if self._trail_extreme is None:
                    self._trail_extreme = favorable
                elif direction > 0:
                    self._trail_extreme = max(self._trail_extreme, favorable)
                else:
                    self._trail_extreme = min(self._trail_extreme, favorable)
            if self._trail_extreme is not None:
                trail = self._trail_extreme - direction * self.config.trailing_offset_ticks * tick_size
                if (direction > 0 and adverse <= trail) or (direction < 0 and adverse >= trail):
                    return True
        return False

    def _clear_exit_state(self) -> None:
        self._entry_reference = None
        self._entry_side = None
        self._exit_armed = False
        self._trail_extreme = None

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
        self._closes.clear()
        self._sma_values.clear()
        self._previous_close = None
        self._previous_sma = None
        self._previous_upper = None
        self._previous_lower = None
        self._clear_exit_state()
        self._exit_pending = False
        self._deferred_entry = None
