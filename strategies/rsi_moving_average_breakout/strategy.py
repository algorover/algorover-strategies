from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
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


TradeMode = Literal["Both", "Long Only", "Short Only"]
TrendFilter = Literal["Above", "Below", "Don't Include"]
PositionSide = Literal[-1, 0, 1]

STRATEGY_SLUG = "rsi-moving-average-breakout"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def trend_filter_matches(close: float, trend_sma: float | None, mode: TrendFilter) -> bool:
    """Return whether the source's optional trend filter accepts the close."""
    if mode == "Don't Include":
        return True
    if trend_sma is None:
        return False
    if mode == "Above":
        return close > trend_sma
    return close < trend_sma


def source_entry_signals(
    *,
    close: float,
    rsi: float,
    long_exit_sma: float,
    short_exit_sma: float,
    trend_sma: float | None,
    trade_mode: TradeMode,
    trend_filter: TrendFilter,
    rsi_upper: float,
    rsi_lower: float,
) -> tuple[bool, bool]:
    """Return source long and short entry signals, in that order."""
    trend_matches = trend_filter_matches(close, trend_sma, trend_filter)
    long_enabled = trade_mode in ("Both", "Long Only")
    short_enabled = trade_mode in ("Both", "Short Only")
    long_entry = long_enabled and trend_matches and rsi < rsi_lower and close < long_exit_sma
    short_entry = short_enabled and trend_matches and rsi > rsi_upper and close > short_exit_sma
    return long_entry, short_entry


def source_exit_signals(
    *,
    close: float,
    long_exit_sma: float,
    short_exit_sma: float,
) -> tuple[bool, bool]:
    """Return source long and short exit signals, in that order."""
    return close > long_exit_sma, close < short_exit_sma


class RsiMovingAverageBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 439860."""

    instrument_id: InstrumentId
    bar_type: BarType
    trade_mode: TradeMode = "Both"
    rsi_length: PositiveInt = 14
    rsi_upper: float = 70.0
    rsi_lower: float = 30.0
    long_exit_length: PositiveInt = 5
    short_exit_length: PositiveInt = 5
    trend_filter: TrendFilter = "Above"
    trend_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.4e-05


class RsiMovingAverageBreakoutStrategy(Strategy):
    """Bar strategy preserving the source RSI, SMA, and position lifecycle.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 1-unit quantity is a
    managed ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversing entry
    first closes the open position reduce-only and opens the new side only from
    ``on_position_closed`` once flat with nothing pending. Added ``stop_loss_pct`` loss
    exit from the actual average fill on completed bars; it (or a position without an
    average entry, e.g. after a restart) cancels open orders and latches reduce-only
    closes until flat, with no entry on that path.
    """

    def __init__(self, config: RsiMovingAverageBreakoutConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        longest_window = max(
            config.long_exit_length,
            config.short_exit_length,
            config.trend_length,
        )
        self._closes: deque[float] = deque(maxlen=longest_window)
        self._exit_pending = False
        self._deferred_entry: tuple[PositionSide, float] | None = None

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

    def _simple_average(self, length: int) -> float | None:
        """Return the trailing close average once the requested window is full."""
        if len(self._closes) < length:
            return None
        values = list(self._closes)
        return sum(values[-length:]) / length

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self._closes.append(close)
        long_exit_sma = self._simple_average(self.config.long_exit_length)
        short_exit_sma = self._simple_average(self.config.short_exit_length)
        trend_sma = self._simple_average(self.config.trend_length)
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
        if (
            not self.rsi.initialized
            or long_exit_sma is None
            or short_exit_sma is None
        ):
            return
        rsi = self.rsi.value * 100.0
        long_entry, short_entry = source_entry_signals(
            close=close,
            rsi=rsi,
            long_exit_sma=long_exit_sma,
            short_exit_sma=short_exit_sma,
            trend_sma=trend_sma,
            trade_mode=self.config.trade_mode,
            trend_filter=self.config.trend_filter,
            rsi_upper=self.config.rsi_upper,
            rsi_lower=self.config.rsi_lower,
        )
        long_exit, short_exit = source_exit_signals(
            close=close,
            long_exit_sma=long_exit_sma,
            short_exit_sma=short_exit_sma,
        )
        # Entry signals take precedence when they reverse an existing position.
        if long_entry:
            self._submit_target(1, close)
        elif short_entry:
            self._submit_target(-1, close)
        else:
            current_side = self._current_side()
            if (current_side == 1 and long_exit) or (current_side == -1 and short_exit):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: PositionSide, price: float) -> None:
        """Open or reverse without pyramiding; a reversal closes before it opens."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._enter(target, price)

    def _enter(self, target: PositionSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._closes.clear()
        self._exit_pending = False
        self._deferred_entry = None
