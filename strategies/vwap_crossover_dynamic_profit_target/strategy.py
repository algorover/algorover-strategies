from __future__ import annotations

from collections import deque
from datetime import timedelta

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


def crossover_signal(
    previous_close: float | None,
    previous_vwap: float | None,
    close: float,
    vwap: float | None,
) -> int:
    """Return 1 for a cross above, -1 for a cross below, or 0 otherwise."""
    if previous_close is None or previous_vwap is None or vwap is None:
        return 0
    if previous_close <= previous_vwap and close > vwap:
        return 1
    if previous_close >= previous_vwap and close < vwap:
        return -1
    return 0


def profit_target_hit(
    position_side: int,
    close: float,
    average_entry_price: float,
    profit_target_ratio: float,
) -> bool:
    """Return whether the close reached the side-specific profit target."""
    if position_side > 0:
        return close >= average_entry_price * (1.0 + profit_target_ratio)
    if position_side < 0:
        return close <= average_entry_price * (1.0 - profit_target_ratio)
    return False


class RollingVwap:
    """Maintain the Pine-style rolling sum of HLC3*volume divided by volume."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[tuple[float, float]] = deque()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0

    @property
    def value(self) -> float | None:
        if len(self._values) < self.period or self._volume_sum <= 0.0:
            return None
        return self._price_volume_sum / self._volume_sum

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        """Add one bar and return the current rolling VWAP when initialized."""
        price_volume = ((high + low + close) / 3.0) * volume
        self._values.append((price_volume, volume))
        self._price_volume_sum += price_volume
        self._volume_sum += volume
        if len(self._values) > self.period:
            old_price_volume, old_volume = self._values.popleft()
            self._price_volume_sum -= old_price_volume
            self._volume_sum -= old_volume
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0


STRATEGY_SLUG = "vwap-crossover-dynamic-profit-target"


class VwapCrossoverDynamicProfitTargetConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cumulative_period: PositiveInt = 14
    profit_target_ratio: PositiveFloat = 0.03
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class VwapCrossoverDynamicProfitTarget(Strategy):
    """Trade close crossovers of a rolling VWAP with symmetric profit targets.

    The implementation preserves FMZ strategy 458193: VWAP uses a rolling sum
    of HLC3 times volume, opposite crossover signals reverse the net position,
    and exits occur only when the close reaches three percent from the average
    entry price.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source fixed 1.0 HYPE quantity maps to
    ``order_fraction`` = 1.0 x 61.133 median HYPEUSDT close / (100000 x 1)). A reversal
    closes reduce-only first and opens the new side in ``on_position_closed`` once the
    account is flat with nothing pending; a profit-target exit bar opens nothing, as in the
    source. The source has no stop-loss; the added ``stop_loss_pct`` loss exit closes
    reduce-only when a completed bar breaches the percentage from the actual average entry,
    then latches until flat with nothing pending.
    """

    def __init__(self, config: VwapCrossoverDynamicProfitTargetConfig) -> None:
        super().__init__(config)
        if config.profit_target_ratio >= 1.0:
            raise ValueError("profit_target_ratio must be less than 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.vwap = RollingVwap(int(config.cumulative_period))
        self._previous_close: float | None = None
        self._previous_vwap: float | None = None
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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if not (closing and signals.get("exit_blocks_entry", False)):
            holds_long = is_long and not closing
            holds_short = is_short and not closing
            if signals["long"] and not holds_long:
                side = OrderSide.BUY
            elif signals["short"] and not holds_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        """Advance the rolling VWAP and return the source crossover and profit-target exits."""
        close = bar.close.as_double()
        current_vwap = self.vwap.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
            bar.volume.as_double(),
        )
        signal = crossover_signal(
            self._previous_close,
            self._previous_vwap,
            close,
            current_vwap,
        )
        self._previous_close = close
        self._previous_vwap = current_vwap
        position_side = self._position_side()
        average_entry_price = self._average_entry_price()
        target_hit = (
            position_side != 0
            and average_entry_price is not None
            and profit_target_hit(
                position_side,
                close,
                average_entry_price,
                float(self.config.profit_target_ratio),
            )
        )
        return {"long": signal > 0, "short": signal < 0,
                "exit_long": bool(target_hit and position_side > 0),
                "exit_short": bool(target_hit and position_side < 0),
                "exit_blocks_entry": True}

    def _update_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._previous_vwap = self.vwap.update(
            bar.high.as_double(),
            bar.low.as_double(),
            close,
            bar.volume.as_double(),
        )
        self._previous_close = close

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        quantities = [position.quantity.as_double() for position in positions]
        total_quantity = sum(quantities)
        if total_quantity <= 0.0:
            return None
        return sum(
            float(position.avg_px_open) * quantity
            for position, quantity in zip(positions, quantities, strict=True)
        ) / total_quantity

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self.vwap.reset()
        self._previous_close = None
        self._previous_vwap = None
        self._exit_pending = False
        self._deferred_entry = None
