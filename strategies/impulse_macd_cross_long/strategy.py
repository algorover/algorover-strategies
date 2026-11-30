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


STRATEGY_SLUG = "impulse-macd-cross-long"


def long_stop_breached(average_entry: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long percent stop from the actual average fill, scaled by 100; unknown entry fails closed."""
    if average_entry is None or average_entry <= 0.0:
        return True
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class PineSmma:
    """Pine ``calc_smma``: SMA seed then SMMA recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) >= self.period:
                self.value = sum(self._seed) / self.period
            return
        p = self.period
        self.value = (self.value * (p - 1) + src) / p


class PineZlema:
    """Pine ``calc_zlema`` via double EMA lag correction."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._ema1: float | None = None
        self._ema2: float | None = None

    @property
    def initialized(self) -> bool:
        return self._ema1 is not None and self._ema2 is not None

    def update(self, src: float) -> float | None:
        self._ema1 = ema_next(self._ema1, src, self.period)
        if self._ema1 is None:
            return None
        self._ema2 = ema_next(self._ema2, self._ema1, self.period)
        if self._ema2 is None:
            return None
        return self._ema1 + (self._ema1 - self._ema2)


class ImpulseMacdCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 34
    signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ImpulseMacdCrossLong(Strategy):
    """Impulse MACD signal crossover long-only with close on crossunder.

    FMZ index 3594 (Multi-timeframe-Trend-Tracking-Strategy-Based-on-Impulse-MACD-and-Dual-Moving-Average-Crossover.md).
    Executable Pine: ``strategy.entry`` on ``ta.crossover(md, sb)``; ``strategy.close`` on
    ``ta.crossunder(md, sb)``. No short leg. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-17: close on crossunder runs before the pending gate; only new
    long entries check leftover pending.

    Managed runtime (Strategy Refactor V3): the legacy balance x notional_fraction
    sizing maps to ``order_fraction`` of ``initial_capital`` x ``leverage`` through
    the shared ``capital_fraction_decision`` with the Runtime exposure snapshot. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bars,
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: ImpulseMacdCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._hi_smma = PineSmma(int(config.ma_length))
        self._lo_smma = PineSmma(int(config.ma_length))
        self._mi_zlema = PineZlema(int(config.ma_length))
        self._impulse_hist: deque[float] = deque(maxlen=int(config.signal_length))
        self._prev_impulse: float | None = None
        self._prev_signal: float | None = None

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
        leftover_pending = self._has_pending()
        long_sig, close_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # Risk exit runs before signal and pending-order checks.
        if self._exit_pending or (
            is_long
            and long_stop_breached(self._average_entry(), bar.low.as_double(), float(self.config.stop_loss_pct))
        ):
            self._latch_risk_exit(is_long)
            return
        if close_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if leftover_pending or not long_sig or is_long:
            return
        self._enter(OrderSide.BUY, close)

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or self.portfolio.is_net_short(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0

        self._hi_smma.update(high)
        self._lo_smma.update(low)
        mi = self._mi_zlema.update(hlc3)

        long_sig = close_sig = False
        if mi is not None and self._hi_smma.initialized and self._lo_smma.initialized:
            hi = self._hi_smma.value
            lo = self._lo_smma.value
            assert hi is not None and lo is not None
            if mi > hi:
                impulse = mi - hi
            elif mi < lo:
                impulse = mi - lo
            else:
                impulse = 0.0
            self._impulse_hist.append(impulse)
            if len(self._impulse_hist) >= int(self.config.signal_length):
                signal = sum(self._impulse_hist) / len(self._impulse_hist)
                if trade and self._prev_impulse is not None and self._prev_signal is not None:
                    long_sig = crossed_over(self._prev_impulse, self._prev_signal, impulse, signal)
                    close_sig = crossed_under(self._prev_impulse, self._prev_signal, impulse, signal)
                self._prev_impulse = impulse
                self._prev_signal = signal

        return long_sig, close_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._hi_smma = PineSmma(int(self.config.ma_length))
        self._lo_smma = PineSmma(int(self.config.ma_length))
        self._mi_zlema = PineZlema(int(self.config.ma_length))
        self._impulse_hist.clear()
        self._prev_impulse = None
        self._prev_signal = None
