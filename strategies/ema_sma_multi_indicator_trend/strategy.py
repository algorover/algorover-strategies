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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-multi-indicator-trend"


PositionSide = Literal[-1, 0, 1]


class PineEma:
    """Calculate Pine-style EMA values seeded from the first sample."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class PineRma:
    """Calculate Pine-style RMA values seeded by a full simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceIndicators:
    """Maintain the exact indicator set used by the source Pine strategy."""

    MA_PERIODS = (10, 20, 30, 50, 100, 200)

    def __init__(
        self,
        *,
        rsi_period: int,
        stochastic_period: int,
        cci_period: int,
        momentum_period: int,
        macd_fast: int,
        macd_slow: int,
        macd_signal: int,
    ) -> None:
        self._ema = {period: PineEma(period) for period in self.MA_PERIODS}
        self._sma = {period: deque(maxlen=period) for period in self.MA_PERIODS}
        self._rsi_gain = PineRma(rsi_period)
        self._rsi_loss = PineRma(rsi_period)
        self._stochastic_highs: deque[float] = deque(maxlen=stochastic_period)
        self._stochastic_lows: deque[float] = deque(maxlen=stochastic_period)
        self._cci_closes: deque[float] = deque(maxlen=cci_period)
        self._momentum_closes: deque[float] = deque(maxlen=momentum_period + 1)
        self._macd_fast = PineEma(macd_fast)
        self._macd_slow = PineEma(macd_slow)
        self._macd_signal = PineEma(macd_signal)
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> int:
        """Update all indicators and return below-count minus above-count."""
        above = 0
        below = 0
        for period in self.MA_PERIODS:
            ema = self._ema[period].update(close)
            self._sma[period].append(close)
            above += int(ema > close)
            below += int(ema < close)
            if len(self._sma[period]) == period:
                sma = sum(self._sma[period]) / period
                above += int(sma > close)
                below += int(sma < close)

        rsi: float | None = None
        if self._previous_close is not None:
            change = close - self._previous_close
            average_gain = self._rsi_gain.update(max(change, 0.0))
            average_loss = self._rsi_loss.update(max(-change, 0.0))
            if average_gain is not None and average_loss is not None:
                if average_loss == 0.0:
                    rsi = 100.0
                elif average_gain == 0.0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
        if rsi is not None:
            above += int(rsi > 50.0)
            below += int(rsi < 50.0)

        self._stochastic_highs.append(high)
        self._stochastic_lows.append(low)
        if len(self._stochastic_highs) == self._stochastic_highs.maxlen:
            highest = max(self._stochastic_highs)
            lowest = min(self._stochastic_lows)
            stochastic = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            above += int(stochastic > 80.0)
            below += int(stochastic < 20.0)

        self._cci_closes.append(close)
        if len(self._cci_closes) == self._cci_closes.maxlen:
            average = sum(self._cci_closes) / len(self._cci_closes)
            deviation = sum(abs(value - average) for value in self._cci_closes) / len(self._cci_closes)
            cci = 0.0 if deviation == 0.0 else (close - average) / (0.015 * deviation)
            above += int(cci > 100.0)
            below += int(cci < -100.0)

        self._momentum_closes.append(close)
        if len(self._momentum_closes) == self._momentum_closes.maxlen:
            momentum = close - self._momentum_closes[0]
            above += int(momentum > 0.0)
            below += int(momentum < 0.0)

        fast = self._macd_fast.update(close)
        slow = self._macd_slow.update(close)
        macd = fast - slow
        signal = self._macd_signal.update(macd)
        histogram = macd - signal
        above += int(histogram > 0.0)
        below += int(histogram < 0.0)

        self._previous_close = close
        return below - above

    def reset(self) -> None:
        for indicator in self._ema.values():
            indicator.reset()
        for values in self._sma.values():
            values.clear()
        self._rsi_gain.reset()
        self._rsi_loss.reset()
        self._stochastic_highs.clear()
        self._stochastic_lows.clear()
        self._cci_closes.clear()
        self._momentum_closes.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._previous_close = None


def desired_action(
    difference: int,
    current_side: PositionSide,
    *,
    entry_long: int,
    entry_short: int,
    close_long: int,
    close_short: int,
) -> PositionSide | None:
    """Return a target side, zero to close, or None to retain the position."""
    if difference > entry_long:
        return 1
    if difference > close_short and current_side == -1:
        return 0
    if difference < entry_short:
        return -1
    if difference < close_long and current_side == 1:
        return 0
    return None


class EmaSmaMultiIndicatorTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 455353."""

    instrument_id: InstrumentId
    bar_type: BarType
    entry_long: int = 12
    entry_short: int = -12
    close_long: int = -9
    close_short: int = 9
    rsi_period: PositiveInt = 14
    stochastic_period: PositiveInt = 14
    cci_period: PositiveInt = 20
    momentum_period: PositiveInt = 10
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 9
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.00186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00224


class EmaSmaMultiIndicatorTrendStrategy(Strategy):
    """Trade the source composite score on completed one-hour bars.

    Managed runtime contract: every entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1.0 ETH maps to ``order_fraction`` at 10x). A strong opposite score
    closes reduce-only first and opens only once flat with no working orders
    (the legacy single order adding the open quantity is removed). Added risk
    exit: ``stop_loss_pct`` from the actual average fill on completed bars; a
    hit, or a position without a strategy position record (e.g. after a
    restart), cancels orders and latches reduce-only closes until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, fill-based percent stop and exit latch.
    """

    def __init__(self, config: EmaSmaMultiIndicatorTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[PositionSide, float] | None = None
        self.instrument: Instrument | None = None
        self.indicators = SourceIndicators(
            rsi_period=config.rsi_period,
            stochastic_period=config.stochastic_period,
            cci_period=config.cci_period,
            momentum_period=config.momentum_period,
            macd_fast=config.macd_fast,
            macd_slow=config.macd_slow,
            macd_signal=config.macd_signal,
        )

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
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        exiting = self._risk_exit_active(bar)
        self._process_bar(
            bar,
            allow_orders=not exiting and bar.ts_event >= self.config.trade_start_ns,
        )
        if exiting:
            self._run_exit_latch()

    def _risk_exit_active(self, bar: Bar) -> bool:
        """Latch the exit on a fill-based stop hit; stays set until flat with no orders."""
        if self._exit_pending:
            return True
        side = self._current_side()
        if side != 0 and self._stop_hit(
            long=side == 1, high=bar.high.as_double(), low=bar.low.as_double(),
        ):
            self._exit_pending = True
        return self._exit_pending

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        difference = self.indicators.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        action = desired_action(
            difference,
            self._current_side(),
            entry_long=self.config.entry_long,
            entry_short=self.config.entry_short,
            close_long=self.config.close_long,
            close_short=self.config.close_short,
        )
        if action == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action is not None:
            self._submit_target(action, bar.close.as_double())

    def _current_side(self) -> PositionSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: PositionSide, price: float) -> None:
        """Open the target side while flat; a reversal closes reduce-only first."""
        current_side = self._current_side()
        if target == 0 or target == current_side or self._open_orders():
            return
        if current_side != 0:
            self._pending_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        target, price = pending
        self._submit_target(target, price)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicators.reset()
        self._exit_pending = False
        self._pending_entry = None
