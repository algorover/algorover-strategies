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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def fmz_decision(
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    close: float,
    ema: float,
    position: str,
    hour: int,
    minute: int,
    stop_level: float | None,
    target_level: float | None,
    stop_loss_percentage: float,
    target_percentage: float,
) -> tuple[str | None, float | None, float | None]:
    """Return the action and persisted price levels for one completed bar."""
    crossed_up = previous_macd <= previous_signal and macd > signal
    long_condition = crossed_up and macd < 0.0 and close > ema and hour < 13

    if long_condition:
        # The FMZ source places its stop above entry; preserve that exact formula.
        stop_level = close * (1.0 + stop_loss_percentage / 100.0)
        target_level = close * (1.0 + target_percentage / 100.0)

    if position == "LONG":
        if stop_level is not None and close < stop_level:
            return "EXIT_LONG", stop_level, target_level
        if target_level is not None and close >= target_level:
            return "EXIT_LONG", stop_level, target_level
        if hour == 15 and minute == 15:
            return "EXIT_LONG", stop_level, target_level
        return None, stop_level, target_level

    if position == "FLAT" and long_condition:
        return "ENTER_LONG", stop_level, target_level
    return None, stop_level, target_level


STRATEGY_SLUG = "macd-200-ema-long"


class Macd200EmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ MACD and 200-period EMA long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    ema_length: PositiveInt = 200
    stop_loss_percentage: PositiveFloat = 0.5
    target_percentage: PositiveFloat = 1.0
    start_hour: int = 9
    start_minute: int = 0
    end_hour: int = 15
    end_minute: int = 15
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0180156


class Macd200EmaLong(Strategy):
    """Bar-based migration of FMZ strategy 435262.

    Strategy Refactor V3: the fixed 1-unit order is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot; ``order_fraction``
    0.015013 reproduces 1 SOL at the 2026-05-22..2026-08-20 median daily close 75.065
    on 5000 USDT at leverage 1. The source close-price stop/target/time exits are kept
    (the source stop sits above the signal close and is re-anchored on each long
    condition, so it is not a loss floor). V3 adds ``stop_loss_pct`` from the actual
    average entry price, checked on completed bar lows; a breach (or a position without
    a strategy position record, for example after a restart) cancels open orders and
    closes reduce-only through a persistent latch until actually flat with nothing
    pending, with no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: Macd200EmaLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_loss_percentage < 0.01:
            raise ValueError("stop_loss_percentage must be at least 0.01")
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        for name, value in (
            ("start_hour", config.start_hour),
            ("end_hour", config.end_hour),
        ):
            if not 0 <= value <= 23:
                raise ValueError(f"{name} must be between 0 and 23")
        for name, value in (
            ("start_minute", config.start_minute),
            ("end_minute", config.end_minute),
        ):
            if not 0 <= value <= 59:
                raise ValueError(f"{name} must be between 0 and 59")

        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_length)
        self.slow_ema = ExponentialMovingAverage(config.slow_length)
        self.signal_ema = ExponentialMovingAverage(config.signal_length)
        self.trend_ema = ExponentialMovingAverage(config.ema_length)
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.stop_level: float | None = None
        self.target_level: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.trend_ema.update_raw(close)
        if not self.fast_ema.initialized or not self.slow_ema.initialized:
            return

        macd = self.fast_ema.value - self.slow_ema.value
        self.signal_ema.update_raw(macd)
        if not self.signal_ema.initialized:
            return

        signal = self.signal_ema.value
        if self.previous_macd is None or self.previous_signal is None:
            self.previous_macd = macd
            self.previous_signal = signal
            return

        if trade and self.trend_ema.initialized:
            self._trade(bar, macd, signal)

        self.previous_macd = macd
        self.previous_signal = signal

    def _trade(self, bar: Bar, macd: float, signal: float) -> None:
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        assert self.previous_macd is not None and self.previous_signal is not None
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        close = bar.close.as_double()
        action, self.stop_level, self.target_level = fmz_decision(
            self.previous_macd,
            self.previous_signal,
            macd,
            signal,
            close,
            self.trend_ema.value,
            "LONG" if is_long else "FLAT",
            timestamp.hour,
            timestamp.minute,
            self.stop_level,
            self.target_level,
            self.config.stop_loss_percentage,
            self.config.target_percentage,
        )
        if action == "ENTER_LONG":
            self._enter(close)
        elif action == "EXIT_LONG":
            self.close_all_positions(trade_id, reduce_only=True)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Missing strategy position record or an unexpected short: exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.signal_ema.reset()
        self.trend_ema.reset()
        self.previous_macd = None
        self.previous_signal = None
        self.stop_level = None
        self.target_level = None
        self._exit_pending = False
