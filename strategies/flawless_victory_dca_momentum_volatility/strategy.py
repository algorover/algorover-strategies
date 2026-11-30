from __future__ import annotations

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
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.position import Position
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "flawless-victory-dca-momentum-volatility"


class FlawlessVictoryDcaMomentumVolatilityStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configure the source's daily long-only momentum and volatility strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 6.604
    take_profit_pct: PositiveFloat = 2.328
    dca_enabled: bool = False
    dca_interval_hours: PositiveInt = 1
    rsi_length: PositiveInt = 14
    bb_length: PositiveInt = 20
    bb_multiplier: PositiveFloat = 1.0
    rsi_lower_level: float = 42.0
    rsi_upper_level: float = 70.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class FlawlessVictoryDcaMomentumVolatilityStrategy(Strategy):
    """Enter source long signals and arm its conditional stop and profit exits.

    Single position: an entry is submitted only while flat with no pending orders
    (``dca_enabled`` only tags the entry and removes it from the conditional exit).
    The opening order is sized only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the legacy 100% balance allocation
    maps to ``order_fraction`` 1.0 at leverage 1). The source stop/take-profit orders
    are still armed only after a sell signal; in addition an always-on completed-bar
    check closes the position reduce-only when the bar low breaches ``stop_loss_pct``
    below the actual average entry price, and latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, always-on
    stop_loss_pct check from the actual average fill and exit latch.
    """

    def __init__(self, config: FlawlessVictoryDcaMomentumVolatilityStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.rsi_lower_level <= 100.0:
            raise ValueError("rsi_lower_level must be between 0 and 100")
        if not 0.0 <= config.rsi_upper_level <= 100.0:
            raise ValueError("rsi_upper_level must be between 0 and 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_multiplier)
        self._previous_close: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi: float | None = None
        self._buy_signal = False
        self._sell_signal = False
        self._entry_exit_eligible = False
        self._exit_orders_active = False
        self._exit_pending = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicators(bar)
        in_position = self.portfolio.is_net_long(
            self.config.instrument_id
        ) or self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
        if not self.bollinger.initialized or self._rsi is None:
            return

        position = self._open_long_position()
        if position is None:
            if self._exit_orders_active:
                self.cancel_all_orders(self.config.instrument_id)
            self._entry_exit_eligible = False
            self._exit_orders_active = False
            if self._buy_signal and not self._has_pending_orders():
                self._submit_entry(bar)
            return

        if (
            self._sell_signal
            and self._entry_exit_eligible
            and not self._exit_orders_active
            and not self._has_pending_orders()
        ):
            self._submit_exit_orders(position)

    def _stop_hit(self, low: float) -> bool:
        """Return True when the completed bar breaches the loss stop from the actual fill."""
        position = self._open_long_position()
        if position is None:
            # Net position without a strategy long record: exit rather than hold unprotected.
            return True
        entry = float(position.avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        self._exit_orders_active = False
        self._entry_exit_eligible = False
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _update_indicators(self, bar: Bar) -> None:
        """Update the daily indicators and cache the source's current signals."""
        close = bar.close.as_double()
        if self._previous_close is not None:
            change = close - self._previous_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))

        self.bollinger.update_raw(close, close, close)
        if self.bollinger.initialized and self._rsi is not None:
            self._buy_signal, self._sell_signal = self._signals(
                close=close,
                lower=self.bollinger.lower,
                upper=self.bollinger.upper,
                rsi=self._rsi,
                rsi_lower_level=self.config.rsi_lower_level,
                rsi_upper_level=self.config.rsi_upper_level,
            )
        else:
            self._buy_signal = False
            self._sell_signal = False
        self._previous_close = close

    def _update_rsi(self, gain: float, loss: float) -> None:
        """Apply Pine's RMA seed and recurrence to close-to-close changes."""
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.config.rsi_length:
                return
            self._average_gain = sum(self._rsi_seed_gains) / self.config.rsi_length
            self._average_loss = sum(self._rsi_seed_losses) / self.config.rsi_length
        else:
            weight = self.config.rsi_length - 1
            self._average_gain = (
                self._average_gain * weight + gain
            ) / self.config.rsi_length
            self._average_loss = (
                self._average_loss * weight + loss
            ) / self.config.rsi_length

        self._rsi = self._rsi_value(self._average_gain, self._average_loss)

    @staticmethod
    def _rsi_value(average_gain: float, average_loss: float) -> float | None:
        """Return the Pine RSI value, including its zero-gain and zero-loss cases."""
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    @staticmethod
    def _signals(
        *,
        close: float,
        lower: float,
        upper: float,
        rsi: float,
        rsi_lower_level: float,
        rsi_upper_level: float,
    ) -> tuple[bool, bool]:
        """Return the source's strict (buy, sell) conditions for one closed bar."""
        return (
            close < lower and rsi > rsi_lower_level,
            close > upper and rsi > rsi_upper_level,
        )

    @staticmethod
    def _is_dca_slot(ts_event: int, interval_hours: int) -> bool:
        """Return whether the UTC bar hour matches Pine's hour modulo condition."""
        hour = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).hour
        return hour % interval_hours == 0

    @staticmethod
    def _exit_levels(
        average_price: float,
        stop_loss_pct: float,
        take_profit_pct: float,
    ) -> tuple[float, float]:
        """Return the source's (stop, take-profit) prices from average entry price."""
        return (
            average_price * (1.0 - stop_loss_pct / 100.0),
            average_price * (1.0 + take_profit_pct / 100.0),
        )

    def _open_long_position(self) -> Position | None:
        """Return this strategy's open long position, if one exists."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return next((position for position in positions if position.is_long), None)

    def _has_pending_orders(self) -> bool:
        """Return whether this strategy has open or in-flight orders."""
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, bar: Bar) -> None:
        """Submit the source entry and retain whether its ID is exit-eligible."""
        assert self.instrument is not None
        dca_entry = self.config.dca_enabled and self._is_dca_slot(
            bar.ts_event,
            self.config.dca_interval_hours,
        )
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            tags=["DCA_LONG" if dca_entry else "LONG"],
        )
        self._entry_exit_eligible = not dca_entry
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

    def _submit_exit_orders(self, position: Position) -> None:
        """Arm separate reduce-only orders matching Pine's linked stop and limit exit."""
        assert self.instrument is not None
        stop_price, take_profit_price = self._exit_levels(
            position.avg_px_open,
            self.config.stop_loss_pct,
            self.config.take_profit_pct,
        )
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=position.quantity,
            trigger_price=self.instrument.make_price(stop_price),
            reduce_only=True,
            tags=["STOP_LOSS"],
        )
        take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=position.quantity,
            price=self.instrument.make_price(take_profit_price),
            reduce_only=True,
            tags=["TAKE_PROFIT"],
        )
        self.submit_order(stop_order, position_id=position.id)
        self.submit_order(take_profit_order, position_id=position.id)
        self._exit_orders_active = True

    def on_order_filled(self, event) -> None:
        """Cancel the sibling exit after a reduce-only order closes the position."""
        if self._exit_orders_active and not self.portfolio.is_net_long(
            self.config.instrument_id
        ):
            self.cancel_all_orders(self.config.instrument_id)
            self._exit_orders_active = False
            self._entry_exit_eligible = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi = None
        self._buy_signal = False
        self._sell_signal = False
        self._entry_exit_eligible = False
        self._exit_orders_active = False
        self._exit_pending = False
