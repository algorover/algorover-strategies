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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tema-lsma-atr-trail-long"


def _linreg(values: deque[float]) -> float | None:
    n = len(values)
    if n == 0:
        return None
    if n == 1:
        return values[0]
    xs = list(range(n))
    x_mean = (n - 1) / 2.0
    y_mean = sum(values) / n
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (n - 1)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Tema:
    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)
        self._e3 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        self._e3.update_raw(self._e2.value)
        if not self._e3.initialized:
            return None
        return 3.0 * self._e1.value - 3.0 * self._e2.value + self._e3.value

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()
        self._e3.reset()


class TemaLsmaAtrTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 25
    slow_length: PositiveInt = 100
    take_profit_1_pct: PositiveFloat = 15.0
    take_profit_1_fraction: PositiveFloat = 0.20
    take_profit_2_pct: PositiveFloat = 30.0
    take_profit_2_fraction: PositiveFloat = 0.20
    stop_loss_pct: PositiveFloat = 5.0
    atr_multiplier: PositiveFloat = 3.5
    atr_period: PositiveInt = 8
    trail_high_lookback: PositiveInt = 50
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TemaLsmaAtrTrailLong(Strategy):
    """Long-only TEMA versus LSMA cross with ATR trail and staged take-profits.

    FMZ index 2981 (Trend-Following-Strategy-Based-on-Triple-EMA-and-Linear-Regression.md).
    Fast TEMA(25) crosses slow LSMA(100) for entry when close sits above the
    50-bar high of the custom ATR trail. Exits on trail breach, reverse cross,
    percent stop, or staged profit targets. Pine tradeType LONG only; percent
    equity sizing becomes managed capital-fraction sizing. Staged TP uses close-triggered
    market partial exits instead of Pine limit ``strategy.exit``.

    Changelog:
    - 2026-08-12: percent stop matches Pine ``close < long_sl_input_level`` only
      (removed intrabar ``low`` stop check).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source close stop (``stop_loss_pct`` below the actual average entry
    ``avg_px_open``) is now checked on every completed bar before indicator readiness and
    pending-order gates; it cancels open orders and latches reduce-only closes until flat
    with nothing pending. A position without a strategy record, or an unexpected short,
    is closed the same way. Staged take-profits remain reduce-only partial closes.
    """

    def __init__(self, config: TemaLsmaAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        for fraction in (config.take_profit_1_fraction, config.take_profit_2_fraction):
            if not 0.0 < fraction <= 1.0:
                raise ValueError("take-profit fractions must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._tema = _Tema(int(config.fast_length))
        self._close_hist: deque[float] = deque(maxlen=int(config.slow_length))
        self._atr = 0.0
        self._prev_close: float | None = None
        self._trail = 0.0
        self._trail_hist: deque[float] = deque(maxlen=int(config.trail_high_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._tp_stage = 0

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
        prior_fast = self._prev_fast
        prior_slow = self._prev_slow
        trail_high, fast, slow, ready = self._advance(bar)
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = False
        if in_position and not self._exit_pending:
            entry = self._average_entry()
            if is_short or entry is None:
                # Unexpected short or no strategy position record: exit, never hold.
                risk_exit = True
            else:
                # Source percent stop: close < entry x (1 - stop_loss_pct%).
                risk_exit = close * 100.0 < entry * (100.0 - float(self.config.stop_loss_pct))
        if self._exit_pending or risk_exit:
            self._tp_stage = 0
            if self._latch_exit(in_position):
                return
            is_long = False
        if not ready or prior_fast is None or prior_slow is None or self._has_pending():
            return

        if is_long:
            entry = self._average_entry()
            reverse = _crossed_over(prior_slow, prior_fast, slow, fast)
            trail_exit = trail_high is not None and close < trail_high
            if reverse or trail_exit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._tp_stage = 0
                is_long = False
            elif entry is not None:
                self._manage_take_profits(entry, close)

        entry_long = (
            _crossed_over(prior_fast, prior_slow, fast, slow)
            and trail_high is not None
            and trail_high < close
        )
        if entry_long and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar) -> tuple[float | None, float, float, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = close if self._prev_close is None else self._prev_close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        period = int(self.config.atr_period)
        if self._prev_close is None:
            self._atr = tr
        else:
            self._atr = self._atr + (tr - self._atr) / period
        self._prev_close = close

        sl1 = float(self.config.atr_multiplier) * self._atr
        prior_trail = self._trail
        if close > prior_trail:
            trail = close - sl1
        elif close < prior_trail and prev_close < prior_trail:
            trail = min(prior_trail, close + sl1)
        else:
            trail = close + sl1
        self._trail = trail
        self._trail_hist.append(trail)
        lookback = int(self.config.trail_high_lookback)
        trail_high = max(self._trail_hist) if len(self._trail_hist) >= lookback else None

        fast = self._tema.update(close)
        self._close_hist.append(close)
        slow = _linreg(self._close_hist) if len(self._close_hist) >= int(self.config.slow_length) else None
        ready = fast is not None and slow is not None and trail_high is not None
        if ready:
            self._prev_fast = fast
            self._prev_slow = slow
            return trail_high, float(fast), float(slow), True
        return trail_high, 0.0, 0.0, False

    def _manage_take_profits(self, entry: float, close: float) -> None:
        targets = (
            (float(self.config.take_profit_1_pct), float(self.config.take_profit_1_fraction)),
            (float(self.config.take_profit_2_pct), float(self.config.take_profit_2_fraction)),
        )
        while self._tp_stage < len(targets):
            pct, fraction = targets[self._tp_stage]
            if close < entry * (1.0 + pct / 100.0):
                break
            self._partial_close(fraction)
            self._tp_stage += 1

    def _partial_close(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        qty = positions[0].quantity
        reduce_qty = self.instrument.make_qty(abs(float(qty)) * fraction, round_down=True)
        if float(reduce_qty) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _average_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        self._tp_stage = 0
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tema.reset()
        self._close_hist.clear()
        self._atr = 0.0
        self._prev_close = None
        self._trail = 0.0
        self._trail_hist.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._tp_stage = 0
        self._exit_pending = False
