from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Signal = Literal["LONG", "SHORT"]
STRATEGY_SLUG = "dual-trend-ema-rsi-macd"


def dual_trend_signal(
    previous_ema_difference: float,
    ema_difference: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
    macd_line: float,
    macd_signal: float,
) -> Signal | None:
    """Return the source signal for the completed bar, if one exists."""
    crossed_above = previous_ema_difference <= 0.0 and ema_difference > 0.0
    crossed_below = previous_ema_difference >= 0.0 and ema_difference < 0.0

    if crossed_above and rsi < rsi_overbought and macd_line > macd_signal:
        return "LONG"
    if crossed_below and rsi > rsi_oversold and macd_line < macd_signal:
        return "SHORT"
    return None


class _PineRsi:
    """Compute Pine RSI from Wilder moving averages of close changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.change_count = 0

    @property
    def initialized(self) -> bool:
        return self.change_count >= self.period

    def update_raw(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.change_count < self.period:
            self.average_gain += gain / self.period
            self.average_loss += loss / self.period
            self.change_count += 1
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period

        if self.initialized:
            if self.average_loss == 0.0:
                self.value = 100.0 if self.average_gain > 0.0 else 50.0
            else:
                relative_strength = self.average_gain / self.average_loss
                self.value = 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.average_gain = 0.0
        self.average_loss = 0.0
        self.value = 0.0
        self.change_count = 0


class _DualTrendIndicators:
    """Maintain the EMA crossover, RSI, and standard EMA MACD state."""

    def __init__(
        self,
        short_ema_period: int,
        long_ema_period: int,
        rsi_period: int,
        macd_fast_period: int,
        macd_slow_period: int,
        macd_signal_period: int,
    ) -> None:
        self.short_ema = ExponentialMovingAverage(short_ema_period)
        self.long_ema = ExponentialMovingAverage(long_ema_period)
        self.rsi = _PineRsi(rsi_period)
        self.macd_fast = ExponentialMovingAverage(macd_fast_period)
        self.macd_slow = ExponentialMovingAverage(macd_slow_period)
        self.macd_signal_ema = ExponentialMovingAverage(macd_signal_period)
        self.previous_ema_difference: float | None = None
        self.ema_difference = 0.0
        self.macd_line = 0.0
        self.macd_signal = 0.0

    @property
    def initialized(self) -> bool:
        return (
            self.short_ema.initialized
            and self.long_ema.initialized
            and self.rsi.initialized
            and self.macd_fast.initialized
            and self.macd_slow.initialized
            and self.macd_signal_ema.initialized
            and self.previous_ema_difference is not None
        )

    def update_raw(self, close: float) -> None:
        self.short_ema.update_raw(close)
        self.long_ema.update_raw(close)
        self.rsi.update_raw(close)
        self.macd_fast.update_raw(close)
        self.macd_slow.update_raw(close)

        if self.macd_fast.initialized and self.macd_slow.initialized:
            self.macd_line = self.macd_fast.value - self.macd_slow.value
            self.macd_signal_ema.update_raw(self.macd_line)
            self.macd_signal = self.macd_signal_ema.value

        if self.short_ema.initialized and self.long_ema.initialized:
            next_difference = self.short_ema.value - self.long_ema.value
            if self.previous_ema_difference is None:
                self.previous_ema_difference = next_difference
                self.ema_difference = next_difference
            else:
                self.previous_ema_difference = self.ema_difference
                self.ema_difference = next_difference

    def reset(self) -> None:
        self.short_ema.reset()
        self.long_ema.reset()
        self.rsi.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal_ema.reset()
        self.previous_ema_difference = None
        self.ema_difference = 0.0
        self.macd_line = 0.0
        self.macd_signal = 0.0


class DualTrendEmaRsiMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0023


class DualTrendEmaRsiMacd(Strategy):
    """Preserve the completed-bar trading behavior of FMZ strategy 453655.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source's
    two-unit netting reversal is replaced by a reduce-only close of the open side;
    the new side opens only in ``on_position_closed`` once the account is flat with
    no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing replacing the fixed
    1-unit quantity, close-then-open reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualTrendEmaRsiMacdConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("The short EMA period must be less than the long EMA period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("The MACD fast period must be less than the slow period")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("The RSI oversold threshold must be below the overbought threshold")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.indicators = _DualTrendIndicators(
            config.short_ema_period,
            config.long_ema_period,
            config.rsi_period,
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self.indicators.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.indicators.update_raw(close)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if not self.indicators.initialized or self._has_pending_orders():
            return

        assert self.indicators.previous_ema_difference is not None
        signal = dual_trend_signal(
            self.indicators.previous_ema_difference,
            self.indicators.ema_difference,
            self.indicators.rsi.value,
            self.config.rsi_overbought,
            self.config.rsi_oversold,
            self.indicators.macd_line,
            self.indicators.macd_signal,
        )
        if signal is None:
            return
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self._exit_pending = False
        self._deferred_entry = None
