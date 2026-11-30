from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-breakthrough-ema-34-crossover"


def breakout_signal(
    previous_close: float,
    previous_ema_high: float,
    previous_ema_low: float,
    current_close: float,
    current_ema_high: float,
    current_ema_low: float,
) -> int:
    """Return 1 for an upper crossover, -1 for a lower crossunder, or 0."""
    if previous_close <= previous_ema_high and current_close > current_ema_high:
        return 1
    if previous_close >= previous_ema_low and current_close < current_ema_low:
        return -1
    return 0


def close_exit_trigger(side: int, close: float, entry_price: float, exit_points: float) -> bool:
    """Return whether the close moved the configured points in the trade direction."""
    if side > 0:
        return close >= entry_price + exit_points
    if side < 0:
        return close <= entry_price - exit_points
    return False


def stop_loss_hit(side: int, low: float, high: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar touched the percent stop from the actual average entry."""
    if side > 0:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side < 0:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


class MomentumBreakthroughEma34CrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 34
    exit_points: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0085


class MomentumBreakthroughEma34Crossover(Strategy):
    """Trade close crossovers of the EMA high and low envelopes.

    Signals use one-hour bar closes. The source exits only after a favorable
    50-point close move from the latest signal price; it does not implement
    the stop-loss described by its prose. Opposite signals reverse positions.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders use the shared
    managed capital-fraction decision with the Runtime exposure snapshot;
    ``order_fraction`` replaces the fixed one-unit quantity. Reversals close
    reduce-only first and open only after ``on_position_closed`` proves the
    account flat with nothing pending. An added ``stop_loss_pct`` stop from the
    actual average entry, the favorable-points exit, and a position without an
    average entry cancel open orders and latch reduce-only closes until flat.
    """

    def __init__(self, config: MomentumBreakthroughEma34CrossoverConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_high = ExponentialMovingAverage(int(config.ema_period))
        self._ema_low = ExponentialMovingAverage(int(config.ema_period))
        self._previous_close: float | None = None
        self._previous_ema_high: float | None = None
        self._previous_ema_low: float | None = None
        self._latest_signal_price: float | None = None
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
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._position_side()
        exit_now = side != 0 and self._exit_triggered(side, bar)
        signal = self._advance_indicators(bar)
        if signal != 0:
            # Pine updates its price array on every signal, even when pyramiding
            # suppresses a same-direction entry. Preserve that exit reference.
            self._latest_signal_price = close
        if exit_now or self._exit_pending:
            if self._latch_exit(side != 0) or exit_now:
                return
            side = 0
        if signal == 0 or self._has_pending_orders():
            return
        if signal == side:
            return
        order_side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if side != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (order_side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(order_side, close)

    def _exit_triggered(self, side: int, bar: Bar) -> bool:
        """Return whether the added loss stop or the source points exit fired."""
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        if stop_loss_hit(
            side,
            bar.low.as_double(),
            bar.high.as_double(),
            average_entry,
            float(self.config.stop_loss_pct),
        ):
            return True
        if self._latest_signal_price is None or self._has_pending_orders():
            return False
        return close_exit_trigger(
            side,
            bar.close.as_double(),
            self._latest_signal_price,
            float(self.config.exit_points),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        order_side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._position_side() != 0 or self._has_pending_orders():
            return
        self._submit_entry(order_side, price)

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

    def _position_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _advance_indicators(self, bar: Bar) -> int:
        close = bar.close.as_double()
        self._ema_high.update_raw(bar.high.as_double())
        self._ema_low.update_raw(bar.low.as_double())
        if not (self._ema_high.initialized and self._ema_low.initialized):
            return 0

        current_ema_high = float(self._ema_high.value)
        current_ema_low = float(self._ema_low.value)
        signal = 0
        if (
            self._previous_close is not None
            and self._previous_ema_high is not None
            and self._previous_ema_low is not None
        ):
            signal = breakout_signal(
                self._previous_close,
                self._previous_ema_high,
                self._previous_ema_low,
                close,
                current_ema_high,
                current_ema_low,
            )
        self._previous_close = close
        self._previous_ema_high = current_ema_high
        self._previous_ema_low = current_ema_low
        return signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed-size market entry from a flat account."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_high.reset()
        self._ema_low.reset()
        self._previous_close = None
        self._previous_ema_high = None
        self._previous_ema_low = None
        self._latest_signal_price = None
        self._exit_pending = False
        self._deferred_entry = None
