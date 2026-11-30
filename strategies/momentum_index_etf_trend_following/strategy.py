from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import atan
from math import degrees

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)

STRATEGY_SLUG = "momentum-index-etf-trend-following"


def moving_average_slope_degrees(
    previous_average: float,
    current_average: float,
    atr: float,
) -> float | None:
    """Return the FMZ moving-average slope angle, or None for an undefined ratio."""
    change = current_average - previous_average
    if atr == 0.0:
        if change > 0.0:
            return 90.0
        if change < 0.0:
            return -90.0
        return None
    return degrees(atan(change / atr))


def trend_signal(
    close: float,
    previous_fast: float,
    previous_slow: float,
    current_fast: float,
    current_slow: float,
    fast_slope: float | None,
    bullish_slope_deg: float,
    bearish_slope_deg: float,
) -> int:
    """Return 1 to enter long, -1 to exit long, or 0 to hold."""
    if fast_slope is None:
        return 0
    crossed_up = previous_fast <= previous_slow and current_fast > current_slow
    trend_continuation = close > current_fast > current_slow
    if (crossed_up or trend_continuation) and fast_slope > bullish_slope_deg:
        return 1
    crossed_down = previous_fast >= previous_slow and current_fast < current_slow
    if crossed_down or fast_slope < bearish_slope_deg:
        return -1
    return 0


class MomentumIndexEtfTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_period: PositiveInt = 50
    slow_sma_period: PositiveInt = 150
    bullish_slope_deg: float = 5.0
    bearish_slope_deg: float = -5.0
    atr_period: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MomentumIndexEtfTrendFollowing(Strategy):
    """Follow the source long-only SMA trend and ATR-normalized slope signals.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy 100% risk_pct of balance maps to ``leverage x order_fraction``
    of ``initial_capital``). The source has no loss
    exit, so a ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is
    checked on every completed bar; it cancels open orders and closes reduce-only,
    latching until actually flat with nothing pending. A net position without a
    strategy position record, or an unexpected short, is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MomentumIndexEtfTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_sma_period >= config.slow_sma_period:
            raise ValueError("fast_sma_period must be less than slow_sma_period")
        if not -90.0 <= config.bullish_slope_deg <= 90.0:
            raise ValueError("bullish_slope_deg must be between -90 and 90")
        if not -90.0 <= config.bearish_slope_deg <= 90.0:
            raise ValueError("bearish_slope_deg must be between -90 and 90")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_closes: deque[float] = deque(maxlen=int(config.fast_sma_period))
        self._slow_closes: deque[float] = deque(maxlen=int(config.slow_sma_period))
        self._true_ranges: deque[float] = deque(maxlen=int(config.atr_period))
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._atr: float | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Long-only: an unexpected short is closed rather than held.
        risk_exit = is_short or (is_long and self._stop_hit(bar.low.as_double()))
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        enter_long, exit_long = signals
        if enter_long and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif exit_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        """Update indicators and return ``(enter_long, exit_long)``."""
        signal = self._update_signal(bar)
        return signal > 0, signal < 0

    def _update_signal(self, bar: Bar) -> int:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))

        self._fast_closes.append(close)
        self._slow_closes.append(close)
        self._update_atr(true_range)
        self._previous_close = close

        if len(self._fast_closes) < self._fast_closes.maxlen:
            return 0
        if len(self._slow_closes) < self._slow_closes.maxlen or self._atr is None:
            return 0

        current_fast = sum(self._fast_closes) / len(self._fast_closes)
        current_slow = sum(self._slow_closes) / len(self._slow_closes)
        signal = 0
        if self._previous_fast is not None and self._previous_slow is not None:
            fast_slope = moving_average_slope_degrees(
                self._previous_fast,
                current_fast,
                self._atr,
            )
            signal = trend_signal(
                close,
                self._previous_fast,
                self._previous_slow,
                current_fast,
                current_slow,
                fast_slope,
                float(self.config.bullish_slope_deg),
                float(self.config.bearish_slope_deg),
            )
        self._previous_fast = current_fast
        self._previous_slow = current_slow
        return signal

    def _update_atr(self, true_range: float) -> None:
        period = int(self.config.atr_period)
        if self._atr is None:
            self._true_ranges.append(true_range)
            if len(self._true_ranges) == period:
                self._atr = sum(self._true_ranges) / period
            return
        self._atr = ((self._atr * (period - 1)) + true_range) / period

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_closes.clear()
        self._slow_closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self._atr = None
        self._exit_pending = False
