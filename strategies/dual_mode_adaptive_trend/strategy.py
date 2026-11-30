from __future__ import annotations

from collections import deque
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


STRATEGY_SLUG = "dual-mode-adaptive-trend"


def risk_size_multiplier(
    *, risk_pct: float, stop_distance: float, price: float, order_fraction: float,
) -> float:
    """Map the source ATR risk sizing onto a bounded multiplier of ``order_fraction``.

    The source notional is ``equity x risk_pct% x leverage x price / stop_distance``. As a
    fraction of the managed budget that is ``(risk_pct / 100) / (stop_distance / price)``;
    it is divided by ``order_fraction`` and capped at 1 so the order never exceeds the
    ``order_fraction`` budget.
    """
    if stop_distance <= 0.0 or price <= 0.0 or order_fraction <= 0.0:
        return 0.0
    risk_fraction = (risk_pct / 100.0) / (stop_distance / price)
    return min(risk_fraction / order_fraction, 1.0)


class DualModeAdaptiveTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 3
    slow_ema_period: PositiveInt = 8
    trend_ema_period: PositiveInt = 55
    atr_period: PositiveInt = 14
    trade_interval_bars: PositiveInt = 72
    stop_loss_atr: PositiveFloat = 1.2
    take_profit_atr: PositiveFloat = 2.0
    risk_pct: PositiveFloat = 1.0
    use_adaptive: bool = True
    adaptive_period: PositiveInt = 14
    warmup_days: PositiveInt = 80
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 5.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6


class _Ema:
    """Incremental EMA with the recursive initialization used by Pine."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        return self.total / self.period if len(self.values) == self.period else None

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _Rma:
    """Wilder moving average used by Pine ATR and RSI."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed.clear()
        self.value = None


class DualModeAdaptiveTrendStrategy(Strategy):
    """Port FMZ 489039 from daily Pine bars without changing its direction.

    EMA crosses select entries. RSI strength switches between trend-following
    and counter-trend conditions, while ATR fixes both protective prices and
    risk-based size at the signal bar. The source's minute-labelled interval is
    evaluated against ``bar_index``, so it is intentionally represented as a
    bar count.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The source risk sizing becomes a bounded
    ``strategy_size_multiplier``: the order notional is
    ``initial_capital x leverage x min(risk fraction, order_fraction)``, where the risk
    fraction is ``(risk_pct / 100) / (ATR stop distance / close)``. The source ATR stop and
    target stay resting reduce-only venue orders. A position found without any resting
    exit order (for example after a restart or a lost bracket leg) is closed reduce-only
    through a latch until actually flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing with bounded risk multiplier,
    stale-exit cleanup before a new bracket, and unprotected-position exit latch.
    """

    def __init__(self, config: DualModeAdaptiveTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.risk_pct > 100.0:
            raise ValueError("risk_pct must be less than or equal to 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _Ema(int(config.fast_ema_period))
        self._slow = _Ema(int(config.slow_ema_period))
        self._trend = _Ema(int(config.trend_ema_period))
        self._short_sma = _Sma(5)
        self._long_sma = _Sma(20)
        self._atr = _Rma(int(config.atr_period))
        self._gain = _Rma(int(config.adaptive_period))
        self._loss = _Rma(int(config.adaptive_period))
        self._previous_close: float | None = None
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._bar_index = -1
        self._last_trade_bar_index = 0
        self._exit_order_ids: set = set()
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
        long_signal, short_signal, atr_value = self._advance(bar, trade=True)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if in_position and not self._exit_pending and not self._has_open_orders() and not self._has_pending():
            # Position without any resting exit order: close instead of holding unprotected.
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if not long_signal and not short_signal:
            return
        if in_position or self._has_pending():
            return
        side = OrderSide.BUY if long_signal else OrderSide.SELL
        self._enter_with_bracket(side, bar.close.as_double(), atr_value)
        self._last_trade_bar_index = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float]:
        """Advance indicators and return long, short, and current ATR."""
        self._bar_index += 1
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        previous_fast = self._previous_fast
        previous_slow = self._previous_slow
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        trend = self._trend.update(close)
        short_sma = self._short_sma.update(close)
        long_sma = self._long_sma.update(close)

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
            change = close - self._previous_close
            average_gain = self._gain.update(max(change, 0.0))
            average_loss = self._loss.update(max(-change, 0.0))
        else:
            average_gain = average_loss = None
        atr_value = self._atr.update(true_range)
        self._previous_close = close
        self._previous_fast = fast
        self._previous_slow = slow

        ready = all(value is not None for value in (short_sma, long_sma, atr_value, average_gain, average_loss))
        if not trade or not ready or previous_fast is None or previous_slow is None:
            return False, False, float(atr_value or 0.0)
        rsi = self._rsi(float(average_gain), float(average_loss))
        cross_up = previous_fast <= previous_slow and fast > slow
        cross_down = previous_fast >= previous_slow and fast < slow
        elapsed = self._bar_index - self._last_trade_bar_index >= int(self.config.trade_interval_bars)
        long_signal, short_signal = self._entry_signals(
            cross_up=cross_up,
            cross_down=cross_down,
            close=close,
            trend_ema=trend,
            short_sma=float(short_sma),
            long_sma=float(long_sma),
            rsi=rsi,
            use_adaptive=bool(self.config.use_adaptive),
        )
        return long_signal and elapsed, short_signal and elapsed, float(atr_value)

    @staticmethod
    def _rsi(average_gain: float, average_loss: float) -> float:
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    @staticmethod
    def _entry_signals(
        *,
        cross_up: bool,
        cross_down: bool,
        close: float,
        trend_ema: float,
        short_sma: float,
        long_sma: float,
        rsi: float,
        use_adaptive: bool,
    ) -> tuple[bool, bool]:
        """Return source-equivalent adaptive long and short conditions."""
        if not use_adaptive:
            return cross_up, cross_down
        is_trending = abs(rsi - 50.0) / 50.0 > 0.3
        if is_trending:
            return (
                cross_up and close > trend_ema and short_sma > long_sma,
                cross_down and close < trend_ema and short_sma < long_sma,
            )
        return cross_up and close < trend_ema, cross_down and close > trend_ema

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_open_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._exit_order_ids.clear()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending() or self._has_open_orders():
            return True
        self._exit_pending = False
        return False

    def _enter_with_bracket(self, side: OrderSide, close: float, atr_value: float) -> None:
        stop_offset = atr_value * float(self.config.stop_loss_atr)
        multiplier = risk_size_multiplier(
            risk_pct=float(self.config.risk_pct),
            stop_distance=stop_offset,
            price=close,
            order_fraction=float(self.config.order_fraction),
        )
        if multiplier <= 0.0:
            return
        quantity = self._quantity(close, multiplier)
        if quantity is None:
            return
        target_offset = atr_value * float(self.config.take_profit_atr)
        stop_raw = close - stop_offset if side == OrderSide.BUY else close + stop_offset
        target_raw = close + target_offset if side == OrderSide.BUY else close - target_offset
        exit_side = OrderSide.SELL if side == OrderSide.BUY else OrderSide.BUY
        entry = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        stop = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop_raw),
            reduce_only=True,
        )
        target = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(target_raw),
            reduce_only=True,
        )
        if self._has_open_orders():
            # Flat: any resting order is a stale reduce-only exit from an earlier bracket.
            self.cancel_all_orders(self.config.instrument_id)
        self._exit_order_ids = {stop.client_order_id, target.client_order_id}
        self.submit_order(entry)
        self.submit_order(stop)
        self.submit_order(target)

    def _quantity(self, price: float, size_multiplier: float = 1.0):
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_order_filled(self, event) -> None:
        if event.client_order_id in self._exit_order_ids:
            self._exit_order_ids.clear()
            self.cancel_all_orders(self.config.instrument_id)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._trend.reset()
        self._short_sma.reset()
        self._long_sma.reset()
        self._atr.reset()
        self._gain.reset()
        self._loss.reset()
        self._previous_close = None
        self._previous_fast = None
        self._previous_slow = None
        self._bar_index = -1
        self._last_trade_bar_index = 0
        self._exit_order_ids.clear()
        self._exit_pending = False
