from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "momentum-bollinger-bands-breakout"


@dataclass(frozen=True)
class SignalPoint:
    """Values required to evaluate one completed source bar."""

    source: float
    basis: float
    upper: float
    lower: float
    moving_average: float


def crossed_over(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a <= previous_b and current_a > current_b


def crossed_under(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a >= previous_b and current_a < current_b


def evaluate_signals(
    previous: SignalPoint,
    current: SignalPoint,
    *,
    use_ma_filter: bool,
    exit_at_basis: bool,
) -> dict[str, bool]:
    """Return entry and exit flags matching the completed-bar Pine conditions."""

    long_cross = crossed_over(previous.source, previous.lower, current.source, current.lower)
    short_cross = crossed_under(previous.source, previous.lower, current.source, current.lower)
    long_entry = long_cross and (not use_ma_filter or current.moving_average < current.lower)
    # The source code intentionally tests the lower band for both short variants.
    short_entry = short_cross and (not use_ma_filter or current.moving_average > current.upper)
    if exit_at_basis:
        exit_position = crossed_over(
            previous.source,
            previous.basis,
            current.source,
            current.basis,
        ) or crossed_under(
            previous.source,
            previous.basis,
            current.source,
            current.basis,
        )
    else:
        exit_position = crossed_over(
            previous.source,
            previous.upper,
            current.source,
            current.upper,
        ) or short_cross
    return {
        "long_entry": long_entry,
        "short_entry": short_entry,
        "exit_position": exit_position,
    }


class MomentumBollingerBandsBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 2.0
    ma_period: PositiveInt = 14
    exit_at_basis: bool = False
    use_ma_filter: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MomentumBollingerBandsBreakout(Strategy):
    """Completed-bar port of FMZ strategy 437659.

    The original strategy uses daily close values. It enters long when close
    crosses above the lower Bollinger band and enters short when close crosses
    below that same lower band. By default, either a close crossing above the
    upper band or below the lower band requests a position exit.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.30
    account-balance notional fraction). An entry against an open position closes
    reduce-only first and opens only in ``on_position_closed`` once flat with nothing
    pending. The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MomentumBollingerBandsBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history_size = max(int(config.bb_length), int(config.ma_period))
        self._closes: deque[float] = deque(maxlen=history_size)
        self._previous_point: SignalPoint | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            in_position = False
        if signals is None or self._has_pending():
            return

        side = None
        if signals["long_entry"] and not is_long:
            side = OrderSide.BUY
        elif signals["short_entry"] and not is_short:
            side = OrderSide.SELL
        price = bar.close.as_double()
        if side is not None and in_position:
            # Entry against the open position: close first, open once flat.
            self._flip(side, price)
        elif signals["exit_position"] and in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side is not None:
            self._enter(side, price)

    def _point(self) -> SignalPoint | None:
        bb_length = int(self.config.bb_length)
        ma_period = int(self.config.ma_period)
        if len(self._closes) < max(bb_length, ma_period):
            return None
        closes = list(self._closes)
        bb_window = closes[-bb_length:]
        basis = sum(bb_window) / bb_length
        variance = sum((value - basis) ** 2 for value in bb_window) / bb_length
        deviation = float(self.config.bb_multiplier) * sqrt(variance)
        ma_window = closes[-ma_period:]
        return SignalPoint(
            source=closes[-1],
            basis=basis,
            upper=basis + deviation,
            lower=basis - deviation,
            moving_average=sum(ma_window) / ma_period,
        )

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        self._closes.append(bar.close.as_double())
        current = self._point()
        previous = self._previous_point
        if current is not None:
            self._previous_point = current
        if not trade or previous is None or current is None:
            return None
        return evaluate_signals(
            previous,
            current,
            use_ma_filter=self.config.use_ma_filter,
            exit_at_basis=self.config.exit_at_basis,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self._previous_point = None
        self._exit_pending = False
        self._deferred_entry = None
