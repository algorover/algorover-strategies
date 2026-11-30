from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class InvertedHammerSignal:
    """Return structure for the source candle measurements and entry signal."""

    body: float
    upper_wick: float
    lower_wick: float
    entry: bool


def pine_ema(previous: float | None, close: float, period: int) -> float | None:
    """Return the next Pine-compatible EMA value, or None when disabled."""
    if period == 0:
        return None
    alpha = 2.0 / (period + 1.0)
    return close if previous is None else alpha * close + (1.0 - alpha) * previous


def inverted_hammer_signal(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    previous_high: float | None,
    ema: float | None,
    downtrend_ema_period: int,
    upper_wick_min: float,
    upper_wick_max: float,
    lower_wick_max: float,
    body_min_pct: float,
    positive_candles_only: bool,
    broke_previous_high: bool,
) -> InvertedHammerSignal:
    """Evaluate the FMZ Pine conditions on one closed source bar."""
    body = abs(close - open_price)
    upper_wick = high - max(open_price, close)
    lower_wick = min(open_price, close) - low
    candle_range = high - low

    upper_wick_qualifies = (
        body * upper_wick_min <= upper_wick <= body * upper_wick_max
        and (
            not broke_previous_high
            or (previous_high is not None and high > previous_high)
        )
    )
    lower_wick_qualifies = lower_wick <= body * lower_wick_max
    body_qualifies = (
        (close > open_price or not positive_candles_only)
        and body > body_min_pct / 100.0 * candle_range
        and (downtrend_ema_period == 0 or (ema is not None and close < ema))
    )
    return InvertedHammerSignal(
        body=body,
        upper_wick=upper_wick,
        lower_wick=lower_wick,
        entry=body_qualifies and upper_wick_qualifies and lower_wick_qualifies,
    )


STRATEGY_SLUG = "inverted-hammer-extended-options"


class InvertedHammerExtendedOptionsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 368717."""

    instrument_id: InstrumentId
    bar_type: BarType
    downtrend_ema_period: int = 10
    upper_wick_min: PositiveFloat = 2.0
    upper_wick_max: PositiveFloat = 20.0
    lower_wick_max: PositiveFloat = 1.0
    body_min_pct: PositiveFloat = 2.0
    positive_candles_only: bool = False
    broke_previous_high: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00611
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.011


class InvertedHammerExtendedOptions(Strategy):
    """Enter long on four-hour inverted hammers; the source has no exit.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed one-unit ``trade_size``). The source
    holds until runtime stop; the added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar low breaches that percentage below the
    actual average entry price (``avg_px_open``, so it survives a restart), then latches
    (cancel open orders, keep closing) until flat with nothing pending. A net position
    without a strategy position record is closed. The instrument is a single linear
    perpetual; "options" in the name refers to the source's configurable candle options.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: InvertedHammerExtendedOptionsConfig) -> None:
        super().__init__(config)
        if config.downtrend_ema_period < 0:
            raise ValueError("downtrend_ema_period must be non-negative")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema: float | None = None
        self._previous_high: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if not signal.entry:
            return
        if self.cache.positions_open(instrument_id=self.config.instrument_id):
            return
        if self._has_pending():
            return
        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not is_long:
            # Unrecorded or non-long net position (the source only opens longs): exit.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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

    def _update_signal(self, bar: Bar) -> InvertedHammerSignal:
        """Update source-series state and return the current closed-bar signal."""
        close = bar.close.as_double()
        self._ema = pine_ema(
            self._ema,
            close,
            self.config.downtrend_ema_period,
        )
        signal = inverted_hammer_signal(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
            previous_high=self._previous_high,
            ema=self._ema,
            downtrend_ema_period=self.config.downtrend_ema_period,
            upper_wick_min=float(self.config.upper_wick_min),
            upper_wick_max=float(self.config.upper_wick_max),
            lower_wick_max=float(self.config.lower_wick_max),
            body_min_pct=float(self.config.body_min_pct),
            positive_candles_only=self.config.positive_candles_only,
            broke_previous_high=self.config.broke_previous_high,
        )
        self._previous_high = bar.high.as_double()
        return signal

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema = None
        self._previous_high = None
        self._exit_pending = False
