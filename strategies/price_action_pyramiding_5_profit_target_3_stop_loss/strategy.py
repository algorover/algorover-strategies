from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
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


STRATEGY_SLUG = "price-action-pyramiding-5-profit-target-3-stop-loss"


def price_drop_signal(previous_closes: tuple[float, ...], close: float, loss_fraction: float) -> bool:
    """Return whether close is below the configured fraction of any lookback close."""
    return any(close < previous * (1.0 - loss_fraction) for previous in previous_closes)


def next_attempt_state(signal: bool, bars_since_attempt: int, cooldown_bars: int) -> tuple[bool, int]:
    """Return ``(attempt_entry, next_bar_count)`` for the Pine cooldown flow."""
    if signal and bars_since_attempt >= cooldown_bars:
        return True, 0
    return False, bars_since_attempt + 1


def take_profit_hit(high: float, entry_reference: float, take_profit_fraction: float) -> bool:
    """Return whether a long position's source-close profit target was reached."""
    return high >= entry_reference * (1.0 + take_profit_fraction)


class PriceActionPyramidingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ strategy 449949."""

    instrument_id: InstrumentId
    bar_type: BarType
    loss_percentage: PositiveFloat = 3.0
    take_profit_percentage: PositiveFloat = 5.0
    lookback_bars: PositiveInt = 5
    cooldown_bars: PositiveInt = 5
    warmup_days: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0012


class PriceActionPyramiding(Strategy):
    """Run the daily long-only price-drop lifecycle from FMZ strategy 449949.

    Pine's default pyramiding setting permits only one open entry. Repeated entry
    calls while invested still reset the source cooldown but do not add exposure.

    Strategy Refactor V3: the single entry path goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the legacy
    fixed 1000 USDT notional maps to order_fraction 0.001 at leverage 10). The
    source ``loss_percentage`` is only the entry drop filter, so ``stop_loss_pct``
    closes when a completed bar's low breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PriceActionPyramidingConfig) -> None:
        super().__init__(config)
        if not 0.01 <= config.loss_percentage < 100.0:
            raise ValueError("The loss percentage must be at least 0.01 and less than 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.previous_closes: deque[float] = deque(maxlen=int(config.lookback_bars))
        self.bars_since_attempt = 0
        self.entry_reference: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_source_state(data.close.as_double(), allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        in_position = is_long or self.portfolio.is_net_short(instrument_id)
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                # Source lookback/cooldown state still advances; no entry on the exit path.
                self._advance_source_state(bar.close.as_double(), allow_entry=False)
                return

        position = self._open_position()
        if (
            position is not None
            and self.entry_reference is not None
            and not self._has_pending_orders()
            and take_profit_hit(
                bar.high.as_double(),
                self.entry_reference,
                float(self.config.take_profit_percentage) / 100.0,
            )
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._advance_source_state(bar.close.as_double(), allow_entry=True)

    def _advance_source_state(self, close: float, allow_entry: bool) -> None:
        """Advance lookback and cooldown state and optionally submit an entry."""
        signal = price_drop_signal(
            tuple(self.previous_closes),
            close,
            float(self.config.loss_percentage) / 100.0,
        )
        attempt, self.bars_since_attempt = next_attempt_state(
            signal,
            self.bars_since_attempt,
            int(self.config.cooldown_bars),
        )
        self.previous_closes.append(close)
        if not attempt or not allow_entry or self._open_position() is not None or self._has_pending_orders():
            return
        if self._submit_entry(close):
            self.entry_reference = close

    def _submit_entry(self, close: float) -> bool:
        """Submit the managed capital-fraction target as a rounded market buy."""
        quantity = self._qty(close)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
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

    def _open_position(self):
        """Return the current strategy position, or None when flat."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.previous_closes.clear()
        self.bars_since_attempt = 0
        self.entry_reference = None
        self._exit_pending = False
