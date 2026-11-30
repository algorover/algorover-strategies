from __future__ import annotations

from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smart-ma-strategy"


def smart_ma_signal(
    color_choice: str,
    *,
    base_increasing: bool,
    fast_value: float,
    slow_value: float,
) -> int:
    """Return 1 to enter, -1 to close, or 0 to preserve the current position."""
    if color_choice == "Composite":
        if base_increasing and fast_value > slow_value:
            return 1
        if not base_increasing and fast_value < slow_value:
            return -1
        return 0
    if color_choice == "Crossover":
        if fast_value > slow_value:
            return 1
        if fast_value < slow_value:
            return -1
        return 0
    if color_choice == "Direction":
        return 1 if base_increasing else -1
    raise ValueError(f"Unsupported color_choice: {color_choice}")


class SmartMaStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    base_ma_length: PositiveInt = 50
    ma_type: str = "SMA"
    color_choice: str = "Composite"
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 30
    start_year: PositiveInt = 1975
    start_month: PositiveInt = 1
    start_day: PositiveInt = 1
    end_year: PositiveInt = 2099
    end_month: PositiveInt = 12
    end_day: PositiveInt = 31
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.27


class SmartMaStrategy(Strategy):
    """Long-only Smart MA strategy migrated from FMZ strategy 435953.

    The source exposes an MA type selector but calculates every moving average
    with SMA. This implementation accepts the original selector values while
    intentionally retaining the executable source behavior.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy 20 percent
    account-balance ``notional_fraction`` 0.2 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed daily bar low breaches the percentage below the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending. A net
    position without a strategy position record or an unexpected short is closed.
    """

    def __init__(self, config: SmartMaStrategyConfig) -> None:
        super().__init__(config)
        if config.ma_type not in {"SMA", "WMA", "EMA"}:
            raise ValueError("ma_type must be SMA, WMA, or EMA")
        if config.color_choice not in {"Composite", "Direction", "Crossover"}:
            raise ValueError("color_choice must be Composite, Direction, or Crossover")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        try:
            self._start_at = datetime(
                int(config.start_year),
                int(config.start_month),
                int(config.start_day),
                tzinfo=timezone.utc,
            )
            self._end_at = datetime(
                int(config.end_year),
                int(config.end_month),
                int(config.end_day),
                23,
                59,
                59,
                999999,
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("Invalid strategy date range") from exc
        if self._start_at > self._end_at:
            raise ValueError("Strategy start date must not exceed end date")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._base_ma = SimpleMovingAverage(int(config.base_ma_length))
        self._fast_ma = SimpleMovingAverage(int(config.fast_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_length))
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or not self._in_date_range(bar) or self._has_pending():
            return

        if signal == 1 and not is_long and not is_short:
            self._enter(bar.close.as_double())
        elif signal == -1 and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> int | None:
        close = bar.close.as_double()
        previous_base = float(self._base_ma.value) if self._base_ma.initialized else None
        self._base_ma.update_raw(close)
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        if previous_base is None or not (
            self._base_ma.initialized
            and self._fast_ma.initialized
            and self._slow_ma.initialized
        ):
            return None

        return smart_ma_signal(
            self.config.color_choice,
            base_increasing=float(self._base_ma.value) > previous_base,
            fast_value=float(self._fast_ma.value),
            slow_value=float(self._slow_ma.value),
        )

    def _in_date_range(self, bar: Bar) -> bool:
        bar_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return self._start_at <= bar_time <= self._end_at

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._base_ma.reset()
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._exit_pending = False
