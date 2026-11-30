from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-linreg-ema-cross-long"
MIN_STOP_LOSS_PCT = 0.1


def _linreg(values: deque[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    sum_x = sum(range(n))
    seq = list(values)
    sum_y = sum(seq)
    sum_xy = sum(i * seq[i] for i in range(n))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return seq[-1]
    slope = (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * (n - 1 - offset)


class MtfLinregEmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ma_length: PositiveInt = 50
    fast_ma_length: PositiveInt = 30
    use_uptrend_filter: bool = False
    uptrend_ma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfLinregEmaCrossLong(Strategy):
    """Daily linreg/EMA cross long with optional uptrend filter.

    FMZ index 4049 (多时间框架MA蒙德里安交叉策略MZ-MA-Cross-Multiple-TimeFrame-Strategy.md).
    Pine ``crossover(fastMA,slowMA)`` opens long; ``crossunder`` or optional
    ``close < upMA`` closes. Slow LRC(50) and fast EDSMA(30) on daily feeds;
    EDSMA approximated with EMA(30). Heikin-Ashi and exotic MA types omitted.
    Source ``period: 1h`` header but executable MAs use ``D`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every long opening is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (long only, no
    adds). The source defines no loss exit; a percent stop from the actual average
    entry (``stop_loss_pct``) is checked on completed bars and latches: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent stop and exit
    latch.
    """

    def __init__(self, config: MtfLinregEmaCrossLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        slow_len = int(config.slow_ma_length)
        fast_len = int(config.fast_ma_length)
        self._slow_closes: deque[float] = deque(maxlen=slow_len)
        self._fast_ema = ExponentialMovingAverage(fast_len)
        self._up_ema = ExponentialMovingAverage(int(config.uptrend_ma_length))
        self._slow_ma: float | None = None
        self._fast_ma: float | None = None
        self._up_ma: float | None = None
        self._prev_slow: float | None = None
        self._prev_fast: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["long"] and not is_long and not is_short:
            self._enter(OrderSide.BUY, close)
        elif signals["close"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        prev_slow = self._prev_slow
        prev_fast = self._prev_fast

        self._slow_closes.append(close)
        if len(self._slow_closes) >= int(self.config.slow_ma_length):
            self._slow_ma = _linreg(self._slow_closes, 0)
        self._fast_ema.update_raw(close)
        if self._fast_ema.initialized:
            self._fast_ma = float(self._fast_ema.value)
        self._up_ema.update_raw(close)
        if self._up_ema.initialized:
            self._up_ma = float(self._up_ema.value)

        if self._slow_ma is None or self._fast_ma is None:
            return None
        if self.config.use_uptrend_filter and self._up_ma is None:
            return None

        long_sig = False
        close_sig = False
        if prev_slow is not None and prev_fast is not None:
            long_sig = prev_fast <= prev_slow and self._fast_ma > self._slow_ma
            cross_down = prev_fast >= prev_slow and self._fast_ma < self._slow_ma
            if self.config.use_uptrend_filter:
                long_sig = long_sig and close > float(self._up_ma)
                close_sig = cross_down or close < float(self._up_ma)
            else:
                close_sig = cross_down

        self._prev_slow = self._slow_ma
        self._prev_fast = self._fast_ma
        if not trade:
            return None
        return {"long": long_sig, "close": close_sig}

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

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self._slow_closes.clear()
        self._fast_ema.reset()
        self._up_ema.reset()
        self._slow_ma = None
        self._fast_ma = None
        self._up_ma = None
        self._prev_slow = None
        self._prev_fast = None
