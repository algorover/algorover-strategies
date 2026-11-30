from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-based-trading-strategy-with-percentage-based-take-profit-and-stop-loss"


def crossed_below(previous: float, current: float, level: float) -> bool:
    """Return Pine-compatible crossunder semantics for a fixed level."""
    return previous >= level and current < level


def crossed_above(previous: float, current: float, level: float) -> bool:
    """Return Pine-compatible crossover semantics for a fixed level."""
    return previous <= level and current > level


def percentage_exit_levels(
    entry_close: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[float, float]:
    """Return the source stop-loss and take-profit close levels."""
    return (
        entry_close * (1.0 - stop_loss_percent / 100.0),
        entry_close * (1.0 + take_profit_percent / 100.0),
    )


def exit_reason(
    *,
    close: float,
    stop_loss_level: float,
    take_profit_level: float,
    previous_rsi: float,
    rsi: float,
    overbought: float,
) -> str | None:
    """Return the first source exit reason evaluated at the bar close."""
    if close <= stop_loss_level:
        return "stop_loss"
    if close >= take_profit_level:
        return "take_profit"
    if crossed_above(previous_rsi, rsi, overbought):
        return "rsi_overbought"
    return None


class RsiPercentageTakeProfitStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 453650."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    take_profit_percent: PositiveFloat = 20.0
    stop_loss_percent: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.01
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.012


class RsiPercentageTakeProfitStopLossStrategy(Strategy):
    """Long-only RSI strategy with percentage exits evaluated on bar closes.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``portfolio_percent`` 10% at venue leverage 10). Stop-loss,
    take-profit and RSI exits cancel open orders and close reduce-only through a latch that
    holds (no entries) until actually flat with nothing pending. After a restart an open
    long without exit levels rebuilds them from the actual average entry; a net long
    without a strategy position record is closed.
    """

    def __init__(self, config: RsiPercentageTakeProfitStopLossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_percent < 100:
            raise ValueError("stop_loss_percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self._previous_rsi: float | None = None
        self._stop_loss_level: float | None = None
        self._take_profit_level: float | None = None
        self._entry_order_id: str | None = None
        self._position_seen = False
        self._exit_pending = False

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
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        current_rsi = self.rsi.value * 100.0 if self.rsi.initialized else None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._position_seen = True
        elif self._position_seen:
            self._clear_position_cycle()

        previous_rsi = self._previous_rsi
        self._previous_rsi = current_rsi
        if current_rsi is None or previous_rsi is None or not allow_orders:
            return

        if is_long and not self._exit_pending and (
            self._stop_loss_level is None or self._take_profit_level is None
        ):
            # Restart without exit levels: rebuild them from the actual average entry.
            entry = self._average_entry()
            if entry is None:
                self._exit_pending = True
            else:
                self._stop_loss_level, self._take_profit_level = percentage_exit_levels(
                    entry,
                    self.config.stop_loss_percent,
                    self.config.take_profit_percent,
                )
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False

        buy_signal = crossed_below(
            previous_rsi,
            current_rsi,
            self.config.rsi_oversold,
        )
        if buy_signal:
            # Pine updates these levels even when pyramiding rejects another entry.
            self._stop_loss_level, self._take_profit_level = percentage_exit_levels(
                close,
                self.config.stop_loss_percent,
                self.config.take_profit_percent,
            )
            if not is_long and self._entry_order_id is None and not self._has_pending():
                self._submit_entry(close)

        if (
            is_long
            and self._stop_loss_level is not None
            and self._take_profit_level is not None
            and exit_reason(
                close=close,
                stop_loss_level=self._stop_loss_level,
                take_profit_level=self._take_profit_level,
                previous_rsi=previous_rsi,
                rsi=current_rsi,
                overbought=self.config.rsi_overbought,
            )
            is not None
        ):
            self._latch_exit(True)

    def _submit_entry(self, close: float) -> None:
        """Submit one market entry sized by the shared managed capital fraction."""
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self._entry_order_id = str(order.client_order_id)
        self.submit_order(order)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_order_filled(self, event) -> None:
        """Clear pending-entry state when the source entry receives a fill."""
        if str(event.client_order_id) == self._entry_order_id:
            self._entry_order_id = None

    def on_order_rejected(self, event) -> None:
        """Allow a later source signal after an entry rejection."""
        if str(event.client_order_id) == self._entry_order_id:
            self._entry_order_id = None
            self._stop_loss_level = None
            self._take_profit_level = None

    def _clear_position_cycle(self) -> None:
        """Clear state after the previously observed long position is flat."""
        self._stop_loss_level = None
        self._take_profit_level = None
        self._entry_order_id = None
        self._position_seen = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._previous_rsi = None
        self._clear_position_cycle()
        self._exit_pending = False
