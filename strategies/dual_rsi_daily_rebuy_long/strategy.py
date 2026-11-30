from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-rsi-daily-rebuy-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class DualRsiDailyRebuyLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    rsi_length: PositiveInt = 7
    daily_rsi_length: PositiveInt = 7
    daily_rsi_min: PositiveFloat = 55.0
    rsi_buy_floor: PositiveFloat = 40.0
    rsi_sell_ceiling: PositiveFloat = 60.0
    stop_loss_pct: PositiveFloat = 5.0
    max_entries: PositiveInt = 3
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.95


class DualRsiDailyRebuyLong(Strategy):
    """Dual RSI long with daily filter, dip rebuy, and percent stop.

    FMZ index 3134 — Adaptive-Range-Trading-System-Based-on-Dual-RSI-Indicators.md.
    Hourly RSI rising from below 40 with daily RSI above 55 opens long; RSI
    falling from above 60 closes. Rebuy on repeat buy signal when price is below
    the first entry. Stop is fixed percent below first entry price. Daily RSI
    uses ``request.security(..., \"D\", ...)`` → separate daily bar feed.
    Bar TF: source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-13: Pine order buy → sell → stop; stop/sell not gated
    by pending orders.

    Every opening order (first entry and each rebuy) goes through one shared managed
    capital-fraction decision with the Runtime exposure snapshot, so rebuys count the
    filled position and reserved opening orders. Rebuys form a bounded cross-event
    pyramid: at most ``max_entries`` opening orders per position (validated as
    ``order_fraction * max_entries <= max_total_exposure_fraction``). Sell-signal and
    stop exits cancel open orders and latch reduce-only closes until actually flat with
    nothing pending; no entry is placed while the latch is active.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bounded rebuy count,
    positive stop_loss_pct bound, scaled stop comparison with average-entry fallback,
    and persistent exit latch.
    """

    def __init__(self, config: DualRsiDailyRebuyLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * int(config.max_entries) > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction * max_entries exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = _derive_bar_type(config.instrument_id, config.daily_bar_spec)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._daily_rsi = RelativeStrengthIndex(
            int(config.daily_rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._daily_rsi_value: float | None = None
        self._prev_rsi: float | None = None
        self._first_buy_price: float | None = None
        self._entries = 0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data)
            elif data.bar_type == self.daily_bar_type:
                self._advance_daily(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_rsi = self._prev_rsi
        rsi_now = self._advance_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if rsi_now is None or prev_rsi is None or self._daily_rsi_value is None:
            return

        close = bar.close.as_double()
        low = bar.low.as_double()

        buy_condition = (
            prev_rsi < self.config.rsi_buy_floor
            and rsi_now > prev_rsi
            and self._daily_rsi_value > self.config.daily_rsi_min
        )
        if buy_condition and not self._has_pending():
            if not is_long:
                self._entries = 0
                if self._enter(OrderSide.BUY, close):
                    self._first_buy_price = close
                    self._entries = 1
            elif (
                self._first_buy_price is not None
                and close < self._first_buy_price
                and self._entries < int(self.config.max_entries)
            ):
                if self._enter(OrderSide.BUY, close):
                    self._entries += 1
            is_long = self.portfolio.is_net_long(self.config.instrument_id)

        sell_condition = (
            prev_rsi > self.config.rsi_sell_ceiling
            and rsi_now < prev_rsi
        )
        if sell_condition and is_long:
            self._first_buy_price = None
            self._latch_exit(True)
            return

        if is_long and self._stop_hit(low):
            self._first_buy_price = None
            self._latch_exit(True)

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
        self._entries = 0
        return False

    def _stop_hit(self, low: float) -> bool:
        """Source stop below the first entry price; average entry after a restart."""
        reference = self._first_buy_price
        if reference is None:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            reference = float(positions[0].avg_px_open)
        if reference <= 0.0:
            return True
        return low * 100.0 <= reference * (100.0 - float(self.config.stop_loss_pct))

    def _advance_signal(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        if self._rsi.initialized:
            self._prev_rsi = float(self._rsi.value)
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        return float(self._rsi.value)

    def _advance_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._daily_rsi.update_raw(close)
        if self._daily_rsi.initialized:
            self._daily_rsi_value = float(self._daily_rsi.value)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._daily_rsi.reset()
        self._daily_rsi_value = None
        self._prev_rsi = None
        self._first_buy_price = None
        self._entries = 0
        self._exit_pending = False
