from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ghost-ma-momentum-fib-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Wma:
    def __init__(self, period: int) -> None:
        self.period = max(int(period), 1)
        self._values: deque[float] = deque(maxlen=self.period)
        self._den = self.period * (self.period + 1) / 2.0

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(v * w for v, w in zip(self._values, range(1, self.period + 1))) / self._den


class _Ema:
    def __init__(self, period: int) -> None:
        self.period = max(int(period), 1)
        self.alpha = 2.0 / (self.period + 1.0)
        self._count = 0
        self._seed = 0.0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._count += 1
            self._seed += value
            if self._count < self.period:
                return None
            self.value = self._seed / self.period
            return self.value
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _GhostMa:
    def __init__(self, length: int) -> None:
        self.length = max(int(length), 1)
        half = max(self.length // 2, 1)
        sqrt_len = max(int(round(math.sqrt(self.length))), 1)
        self._wma_half = _Wma(half)
        self._wma_full = _Wma(self.length)
        self._wma_out = _Wma(sqrt_len)

    def update(self, value: float) -> float | None:
        wh = self._wma_half.update(value)
        wf = self._wma_full.update(value)
        if wh is None or wf is None:
            return None
        return self._wma_out.update(2.0 * wh - wf)


class GhostMaMomentumFibBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gma_length: PositiveInt = 20
    momentum_length: PositiveInt = 20
    momentum_smoothing: PositiveInt = 10
    swing_lookback: PositiveInt = 50
    fib_tp_ratio: PositiveFloat = 0.618
    fib_sl_ratio: PositiveFloat = 0.382
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GhostMaMomentumFibBracketFlip(Strategy):
    """Ghost MA crossover with normalized momentum and Fibonacci bracket exits.

    FMZ index 4545 (幽灵移动平均与动量结合的斐波那契目标价与止损策略-Ghost-Moving-Average-with-Momentum-Integration-and-Fibonacci-Target-Stop-Loss-Strategy.md).
    Pine: long on ``ta.crossover(src, gma)`` with ``normalizedMomentum > 0``; short on
    ``crossunder`` with momentum negative; ``strategy.exit`` at fib swing ``0.618`` TP /
    ``0.382`` SL from lookback range. Source ``period: 3d`` → ``3-DAY-LAST-EXTERNAL``
    (Binance ``3d`` allow-list; catalog ``3-DAY-LAST-EXTERNAL``).
    Review 2026-08-19: fib range uses partial ``ta.highest``/``ta.lowest`` window; momentum
    stdev window matches ``ta.stdev(momentum, momentumLength)`` length.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The source Fibonacci stop is the loss exit; an open position without
    recorded brackets (restart) gets them rebuilt from the actual average entry price and
    the current swing range, or is closed when that is impossible. Bracket exits latch
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket rebuild on restart and exit latch.
    """

    def __init__(self, config: GhostMaMomentumFibBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.fib_sl_ratio < 0.01:
            raise ValueError("fib_sl_ratio must be at least 0.01")
        lb = int(config.swing_lookback)
        ml = int(config.momentum_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gma = _GhostMa(int(config.gma_length))
        self._closes: deque[float] = deque(maxlen=ml + 1)
        self._momentum_raw: deque[float] = deque(maxlen=ml)
        self._momentum_ema = _Ema(int(config.momentum_smoothing))
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._prev_close: float | None = None
        self._prev_gma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        pending = self._has_pending()
        signals = None if pending else self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._ensure_brackets(long=is_long)
        elif not pending:
            self._clear_brackets()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._exit_pending or (
            (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low)
        ):
            self._clear_brackets()
            if self._latch_exit():
                return
            is_long = is_short = False
        if pending or signals is None:
            return
        long_entry, short_entry, close, high, low = signals

        side: OrderSide | None = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close the opposite side first; open only once on_position_closed proves flat.
            self._clear_brackets()
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _ensure_brackets(self, *, long: bool) -> None:
        """Rebuild missing brackets (restart) from the actual average fill, else exit."""
        if self._stop_price > 0.0:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry > 0.0:
            self._set_brackets(entry, long=long)
        if self._stop_price <= 0.0:
            # No safe stop can be derived: close rather than hold unprotected.
            self._exit_pending = True

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _normalized_momentum(self) -> float | None:
        if len(self._closes) < int(self.config.momentum_length) + 1:
            return None
        closes = list(self._closes)
        momentum = closes[-1] - closes[0]
        self._momentum_raw.append(momentum)
        if len(self._momentum_raw) < int(self.config.momentum_length):
            return None
        smooth = self._momentum_ema.update(momentum)
        if smooth is None:
            return None
        vals = list(self._momentum_raw)
        mean = sum(vals) / len(vals)
        var = sum((v - mean) ** 2 for v in vals) / len(vals)
        stdev = math.sqrt(var)
        if stdev <= 0.0:
            return 0.0
        return smooth / stdev

    def _fib_range(self) -> float | None:
        if not self._highs:
            return None
        return max(self._highs) - min(self._lows)

    def _set_brackets(self, entry: float, *, long: bool) -> None:
        fib_range = self._fib_range()
        if fib_range is None or fib_range <= 0.0:
            self._clear_brackets()
            return
        tp_mult = float(self.config.fib_tp_ratio)
        sl_mult = float(self.config.fib_sl_ratio)
        if long:
            self._take_profit_price = entry + fib_range * tp_mult
            self._stop_price = entry - fib_range * sl_mult
        else:
            self._take_profit_price = entry - fib_range * tp_mult
            self._stop_price = entry + fib_range * sl_mult

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        # The stop stays live even when a short target would be at or below zero.
        stop, target = self._stop_price, self._take_profit_price
        if long:
            return (stop > 0.0 and low <= stop) or (target > 0.0 and high >= target)
        return (stop > 0.0 and high >= stop) or (target > 0.0 and low <= target)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        gma = self._gma.update(close)
        norm_mom = self._normalized_momentum()
        if gma is None or norm_mom is None:
            self._prev_close = close
            self._prev_gma = gma
            return None
        long_entry = short_entry = False
        prev_close = self._prev_close
        prev_gma = self._prev_gma
        if trade and prev_close is not None and prev_gma is not None:
            long_entry = _crossed_over(prev_close, prev_gma, close, gma) and norm_mom > 0.0
            short_entry = _crossed_under(prev_close, prev_gma, close, gma) and norm_mom < 0.0
        self._prev_close = close
        self._prev_gma = gma
        if not trade:
            return None
        return long_entry, short_entry, close, high, low

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        self._set_brackets(price, long=side == OrderSide.BUY)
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
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._exit_pending = False
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
