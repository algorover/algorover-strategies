from __future__ import annotations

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


STRATEGY_SLUG = "dual-momentum-breakthrough-confirmation"


class DualMomentumBreakthroughConfirmationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wpr_length: PositiveInt = 30
    wpr_upper: int = -20
    wpr_lower: int = -80
    rsi_length: PositiveInt = 7
    rsi_upper: int = 80
    rsi_lower: int = 20
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualMomentumBreakthroughConfirmation(Strategy):
    """Trade simultaneous Williams %R and RSI threshold crossings.

    The implementation follows FMZ strategy 474961 on completed one-hour bars.
    An opposite entry closes the current position reduce-only and opens the new side only
    after ``on_position_closed`` proves the account flat with no pending orders.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed one-unit order maps to ``order_fraction``).
    The added ``stop_loss_pct`` loss exit closes reduce-only when a completed bar breaches
    the percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMomentumBreakthroughConfirmationConfig) -> None:
        super().__init__(config)
        if not -100 <= config.wpr_lower < config.wpr_upper <= 0:
            raise ValueError("Williams %R bands must satisfy -100 <= lower < upper <= 0")
        if not 0 <= config.rsi_lower < config.rsi_upper <= 100:
            raise ValueError("RSI bands must satisfy 0 <= lower < upper <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._previous_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._previous_wpr: float | None = None
        self._previous_rsi: float | None = None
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
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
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
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending():
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self.cancel_all_orders(self.config.instrument_id)
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    @staticmethod
    def _cross_signal(
        previous_wpr: float,
        current_wpr: float,
        previous_rsi: float,
        current_rsi: float,
        *,
        wpr_lower: float,
        wpr_upper: float,
        rsi_lower: float,
        rsi_upper: float,
    ) -> int:
        """Return 1 for a simultaneous upward cross, -1 for a downward cross."""
        long_signal = (
            previous_wpr <= wpr_lower < current_wpr
            and previous_rsi <= rsi_lower < current_rsi
        )
        short_signal = (
            previous_wpr >= wpr_upper > current_wpr
            and previous_rsi >= rsi_upper > current_rsi
        )
        if long_signal:
            return 1
        if short_signal:
            return -1
        return 0

    def _advance(self, bar: Bar) -> int:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) > int(self.config.wpr_length):
            self._highs.pop(0)
            self._lows.pop(0)

        rsi = self._update_rsi(close)
        wpr = self._williams_r(close)
        if wpr is None or rsi is None:
            self._previous_wpr = None
            self._previous_rsi = None
            return 0

        signal = 0
        if (
            self._previous_wpr is not None
            and self._previous_rsi is not None
        ):
            signal = self._cross_signal(
                self._previous_wpr,
                wpr,
                self._previous_rsi,
                rsi,
                wpr_lower=float(self.config.wpr_lower),
                wpr_upper=float(self.config.wpr_upper),
                rsi_lower=float(self.config.rsi_lower),
                rsi_upper=float(self.config.rsi_upper),
            )
        self._previous_wpr = wpr
        self._previous_rsi = rsi
        return signal

    def _williams_r(self, close: float) -> float | None:
        if len(self._highs) < int(self.config.wpr_length):
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        price_range = highest - lowest
        if price_range == 0.0:
            return None
        return -100.0 * (highest - close) / price_range

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)

        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < length:
                return None
            self._average_gain = sum(self._rsi_seed_gains) / length
            self._average_loss = sum(self._rsi_seed_losses) / length
        else:
            self._average_gain = ((length - 1) * self._average_gain + gain) / length
            self._average_loss = ((length - 1) * self._average_loss + loss) / length

        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            ),
        )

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
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._previous_wpr = None
        self._previous_rsi = None
        self._exit_pending = False
        self._deferred_entry = None
