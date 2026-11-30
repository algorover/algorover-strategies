from __future__ import annotations

from dataclasses import dataclass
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



STRATEGY_SLUG = "heikin-ashi-candle-long"


@dataclass(frozen=True)
class _HeikinAshiState:
    open: float
    close: float


def is_long_signal(colors: list[bool], validation_period: int) -> bool:
    """Return true after one red HA candle followed by the required green candles."""
    if validation_period < 1:
        raise ValueError("validation_period must be at least 1")
    required = validation_period + 1
    return len(colors) >= required and not colors[-required] and all(colors[-validation_period:])


def protective_exit_reason(
    *,
    bar_high: float,
    bar_low: float,
    take_profit_price: float,
    stop_price: float,
) -> str | None:
    """Resolve protective exits conservatively when both levels occur in one bar."""
    if stop_price > 0.0 and bar_low <= stop_price:
        return "stop"
    if take_profit_price > 0.0 and bar_high >= take_profit_price:
        return "take_profit"
    return None


class HeikinAshiCandleLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    validation_period: PositiveInt = 3
    take_profit_pct: float = 1.0
    stop_loss_pct: PositiveFloat = 25.0
    trailing_stop_pct: PositiveFloat = 0.2
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class HeikinAshiCandleLong(Strategy):
    """Long-only Heikin-Ashi candle reversal strategy from FMZ strategy 427894.

    The source enters after a red Heikin-Ashi candle followed by a configurable
    run of green candles. Percent inputs remain in their original percentage units.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1-unit quantity capped by the active
    position limit maps to ``order_fraction``). The source take-profit, fixed stop and
    trailing stop are kept; after a restart without local entry state they are rebuilt from
    the actual average entry price. Any exit cancels open orders and closes reduce-only,
    then latches until the account is flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild and
    exit latch; stop percentages must be at least 0.1.
    """

    def __init__(self, config: HeikinAshiCandleLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if float(config.take_profit_pct) < 0.0:
            raise ValueError("take_profit_pct must be non-negative")
        for name in ("stop_loss_pct", "trailing_stop_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ha_previous: _HeikinAshiState | None = None
        self._colors: list[bool] = []
        self._entry_price = 0.0
        self._highest_price = 0.0
        self._exit_pending = False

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

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_hit = in_position and not self._exit_pending and self._exit_hit(bar, is_long=is_long)

        signal = self._advance(bar)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if not signal or in_position or self._has_pending():
            return

        close = bar.close.as_double()
        if self._enter(OrderSide.BUY, close):
            self._entry_price = close
            self._highest_price = close

    def _exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Evaluate the source take-profit, fixed stop and trailing stop."""
        if not is_long:
            return True
        if self._entry_price <= 0.0:
            # Restart without local state: rebuild the levels from the actual average fill.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                return True
            self._entry_price = entry
            self._highest_price = entry
        self._highest_price = max(self._highest_price, bar.high.as_double())
        reason = protective_exit_reason(
            bar_high=bar.high.as_double(),
            bar_low=bar.low.as_double(),
            take_profit_price=self._take_profit_price(),
            stop_price=self._effective_stop_price(),
        )
        return reason is not None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_position_state()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar) -> bool:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_previous is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_previous.open + self._ha_previous.close) / 2.0
        self._ha_previous = _HeikinAshiState(open=ha_open, close=ha_close)
        self._colors.append(ha_close > ha_open)
        keep = int(self.config.validation_period) + 1
        if len(self._colors) > keep:
            del self._colors[:-keep]
        return is_long_signal(self._colors, int(self.config.validation_period))

    def _take_profit_price(self) -> float:
        pct = float(self.config.take_profit_pct) / 100.0
        return self._entry_price * (1.0 + pct) if pct > 0.0 else 0.0

    def _effective_stop_price(self) -> float:
        fixed_pct = float(self.config.stop_loss_pct) / 100.0
        trailing_pct = float(self.config.trailing_stop_pct) / 100.0
        fixed = self._entry_price * (1.0 - fixed_pct) if fixed_pct > 0.0 else 0.0
        trailing = self._highest_price * (1.0 - trailing_pct) if trailing_pct > 0.0 else 0.0
        return max(fixed, trailing)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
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

    def _clear_position_state(self) -> None:
        self._entry_price = 0.0
        self._highest_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ha_previous = None
        self._colors.clear()
        self._clear_position_state()
        self._exit_pending = False
