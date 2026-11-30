from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def in_entry_window(enter_hour: float, leave_hour: float, hour_frac: float) -> bool:
    if enter_hour < leave_hour:
        return enter_hour <= hour_frac < leave_hour
    return hour_frac >= enter_hour or hour_frac < leave_hour


def in_exit_window(enter_hour: float, leave_hour: float, hour_frac: float) -> bool:
    if enter_hour < leave_hour:
        return hour_frac >= leave_hour or hour_frac < enter_hour
    return leave_hour <= hour_frac < enter_hour


STRATEGY_SLUG = "scheduled-hour-entry-exit-long"


class ScheduledHourEntryExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    enter_hour: float = 0.0
    leave_hour: float = 8.0
    stop_loss_pct: PositiveFloat = 0.5
    enable_stop_loss: bool = True
    ref_high_stop: bool = True
    stop_profit_pct: PositiveFloat = 0.5
    enable_stop_profit: bool = False
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ScheduledHourEntryExitLong(Strategy):
    """Clock-window long with optional trailing percent stop.

    FMZ index 4390 (定点进场下单定点离场卖单.md). Executable JS buys once when the
    fractional UTC hour sits inside the configured entry window and sells when the
    exit window opens; optional stop uses ``StopLoss/100`` from ``RefHigh`` peak or
    average entry.     FMZ tick retries are approximated on ``1-HOUR-LAST-EXTERNAL`` bar
    opens; stop exits keep ``state=1`` until the leave-hour window like FMZ JS.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing fixed
    ``UsedFund`` sizing). ``enable_stop_loss`` must stay true (the percent stop is the loss
    exit); a stop exit cancels open orders and latches reduce-only closes until flat with
    nothing pending. After a restart an open long rebuilds the stop reference from the
    actual average entry price, or is closed when there is no strategy position record.
    """

    def __init__(self, config: ScheduledHourEntryExitLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not config.enable_stop_loss:
            raise ValueError("enable_stop_loss must be true (the percent stop is the loss exit)")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.enter_hour == config.leave_hour:
            raise ValueError("enter_hour and leave_hour must differ")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._session_state = 0
        self._entry_price = 0.0
        self._ref_high = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = is_long = False
        if in_position and (self._session_state == 0 or self._entry_price <= 0.0):
            if not is_long or not self._rebuild_entry():
                self._latch_exit(True)
                return
        action = self._advance(bar, trade=True)
        if action is None or self._has_pending():
            return
        close = bar.close.as_double()
        if action == "enter":
            self._enter(close)
            self._entry_price = close
            self._ref_high = close
            self._session_state = 1
        elif action == "exit_window":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._session_state = 0
            self._entry_price = 0.0
            self._ref_high = 0.0
        elif action == "exit_stop":
            self._latch_exit(True)

    def _rebuild_entry(self) -> bool:
        """Restart recovery: rebuild the stop reference from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._entry_price = float(positions[0].avg_px_open)
        self._ref_high = self._entry_price
        self._session_state = 1
        return True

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

    def _hour_fraction(self, bar: Bar) -> float:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.hour + ts.minute / 60.0

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        hour_frac = self._hour_fraction(bar)
        enter_h = float(self.config.enter_hour)
        leave_h = float(self.config.leave_hour)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if trade and self._session_state == 1 and self.portfolio.is_net_long(self.config.instrument_id):
            if self.config.ref_high_stop:
                self._ref_high = max(self._ref_high, high)
            ref = self._ref_high if self.config.ref_high_stop else self._entry_price
            if ref > 0.0:
                loss_ratio = (ref - close) / ref
                profit_ratio = (close - self._entry_price) / self._entry_price if self._entry_price > 0.0 else 0.0
                if (
                    self.config.enable_stop_loss
                    and close < ref
                    and loss_ratio >= float(self.config.stop_loss_pct) / 100.0
                ):
                    return "exit_stop"
                if (
                    self.config.enable_stop_profit
                    and close > self._entry_price
                    and profit_ratio >= float(self.config.stop_profit_pct) / 100.0
                ):
                    return "exit_stop"

        if not trade:
            return None

        if self._session_state == 0 and in_entry_window(enter_h, leave_h, hour_frac):
            return "enter"
        if self._session_state == 1 and in_exit_window(enter_h, leave_h, hour_frac):
            return "exit_window"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._session_state = 0
        self._entry_price = 0.0
        self._ref_high = 0.0
        self._exit_pending = False
