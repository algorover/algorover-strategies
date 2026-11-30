from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.events import OrderFilled
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderRsi:
    """Incrementally calculate Pine-compatible Wilder RSI values."""

    def __init__(self, length: int) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        self.length = length
        self._previous_close: float | None = None
        self._seed_gains: deque[float] = deque(maxlen=length)
        self._seed_losses: deque[float] = deque(maxlen=length)
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Consume one close and return RSI after the complete warm-up window."""
        if self._previous_close is None:
            self._previous_close = close
            return None

        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._average_gain = sum(self._seed_gains) / self.length
            self._average_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length

        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        """Clear all accumulated values."""
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


def fixed_exit_levels(
    entry_price: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> tuple[float, float]:
    """Return the fixed take-profit and stop-loss prices for a long entry."""
    return (
        entry_price * (1.0 + take_profit_pct),
        entry_price * (1.0 - stop_loss_pct),
    )


def long_exit_reason(
    bar_open: float,
    bar_high: float,
    bar_low: float,
    take_profit_price: float,
    stop_loss_price: float,
) -> str | None:
    """Resolve fixed exits using TradingView's assumed intrabar price path."""
    take_hit = bar_high >= take_profit_price
    stop_hit = bar_low <= stop_loss_price
    if take_hit and stop_hit:
        high_first = abs(bar_open - bar_high) < abs(bar_open - bar_low)
        return "take_profit" if high_first else "stop_loss"
    if take_hit:
        return "take_profit"
    if stop_hit:
        return "stop_loss"
    return None


STRATEGY_SLUG = "rsi-trend-tracking-long-only"


class RsiTrendTrackingLongOnlyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold_level: float = 25.0
    take_profit_pct: PositiveFloat = 0.07
    stop_loss_pct: PositiveFloat = 0.035
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiTrendTrackingLongOnly(Strategy):
    """Long-only RSI strategy migrated from FMZ strategy 437800.

    The strategy enters while RSI is below the source threshold. Each filled
    entry receives fixed percentage exit levels. High and low bar prices are
    evaluated with TradingView's documented intrabar path assumption when both
    levels occur in the same bar.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stop-loss hit now latches: cancel open orders and keep
    closing reduce-only until flat with nothing pending. After a restart the fixed exit
    levels are rebuilt from the actual average entry price; a net position without a
    strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop exit latch and
    restart rebuild of exit levels.
    """

    def __init__(self, config: RsiTrendTrackingLongOnlyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.oversold_level <= 100.0:
            raise ValueError("oversold_level must be between 0 and 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = WilderRsi(int(config.rsi_length))
        self._entry_price: float | None = None
        self._entry_pending = False
        self._exit_pending = False
        self._deferred_entry = None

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float | None, str | None]:
        rsi = self._rsi.update(bar.close.as_double())
        is_long = is_short = in_position = False
        if trade:
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            in_position = is_long or is_short
            if in_position and not self._exit_pending and self._entry_price is None:
                # Restart without exit levels: rebuild them from the actual fill.
                entry = self._avg_entry()
                if entry is None or is_short:
                    self._exit_pending = True
                else:
                    self._entry_price = entry
        exit_reason = None
        if self._entry_price is not None:
            take_profit, stop_loss = fixed_exit_levels(
                self._entry_price,
                self.config.take_profit_pct,
                self.config.stop_loss_pct,
            )
            exit_reason = long_exit_reason(
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                take_profit,
                stop_loss,
            )

        if not trade:
            return rsi, exit_reason
        if exit_reason == "stop_loss" and is_long:
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return rsi, exit_reason
            self._entry_price = None
            is_long = False
        if not self._has_pending():
            if exit_reason is not None and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif (
                rsi is not None
                and rsi < self.config.oversold_level
                and not is_long
                and not self._entry_pending
            ):
                self._enter(bar.close.as_double())
        return rsi, exit_reason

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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_pending = True

    def _quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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

    def on_order_filled(self, event: OrderFilled) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if event.order_side == OrderSide.BUY:
            self._entry_price = event.last_px.as_double()
            self._entry_pending = False
        elif event.order_side == OrderSide.SELL:
            self._entry_price = None

    def on_order_denied(self, event) -> None:
        self._entry_pending = False

    def on_order_rejected(self, event) -> None:
        self._entry_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._entry_price = None
        self._entry_pending = False
        self._exit_pending = False
