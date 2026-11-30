from __future__ import annotations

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


STRATEGY_SLUG = "weekly-ema-cross-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WeeklyEmaCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 42
    mid_length: PositiveInt = 84
    slow_length: PositiveInt = 182
    warmup_days: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WeeklyEmaCrossLong(Strategy):
    """Weekly-mapped EMA golden/death crosses on daily bars.

    FMZ index 3193 (Daily-Trading-Strategy-Based-on-Weekly-EMAs.md). Uses EMA
    lengths 42/84/182 (weekly 6/12/26 mapped to daily). Long on 42/84 or 84/182
    golden cross; close on matching death cross. Pine ``pyramiding=100`` collapsed
    to a single NETTING position. Source ``period: 3h`` unsupported on Binance →
    ``1-DAY-LAST-EXTERNAL`` per weekly-to-daily mapping. Long only.

    V3: the opening is sized from ``initial_capital x leverage x order_fraction``
    under the Runtime current-equity exposure cap; an added ``stop_loss_pct`` from
    the actual average fill closes reduce-only through a persistent exit latch.
    """

    def __init__(self, config: WeeklyEmaCrossLongConfig) -> None:
        super().__init__(config)
        if not (config.fast_length < config.mid_length < config.slow_length):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_length))
        self._ema_mid = ExponentialMovingAverage(int(config.mid_length))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_length))
        self._prev_fast_mid_fast: float | None = None
        self._prev_fast_mid_mid: float | None = None
        self._prev_mid_slow_mid: float | None = None
        self._prev_mid_slow_slow: float | None = None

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
            self._update_emas(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._update_emas(bar.close.as_double())
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        enter_1, exit_1, enter_2, exit_2 = signals
        close = bar.close.as_double()

        if (enter_1 or enter_2) and not is_long:
            self._enter_long(close)
        elif (exit_1 or exit_2) and is_long:
            self._close_long()

    def _update_emas(self, close: float) -> tuple[bool, bool, bool, bool] | None:
        prev_fm_fast = self._prev_fast_mid_fast
        prev_fm_mid = self._prev_fast_mid_mid
        prev_ms_mid = self._prev_mid_slow_mid
        prev_ms_slow = self._prev_mid_slow_slow

        self._ema_fast.update_raw(close)
        self._ema_mid.update_raw(close)
        self._ema_slow.update_raw(close)
        if not (self._ema_fast.initialized and self._ema_mid.initialized and self._ema_slow.initialized):
            return None

        fast = float(self._ema_fast.value)
        mid = float(self._ema_mid.value)
        slow = float(self._ema_slow.value)

        enter_1 = exit_1 = enter_2 = exit_2 = False
        if prev_fm_fast is not None and prev_fm_mid is not None:
            enter_1 = _crossed_over(prev_fm_fast, prev_fm_mid, fast, mid) and fast > mid
            exit_1 = _crossed_under(prev_fm_fast, prev_fm_mid, fast, mid) and fast < mid
        if prev_ms_mid is not None and prev_ms_slow is not None:
            enter_2 = _crossed_over(prev_ms_mid, prev_ms_slow, mid, slow) and mid > slow
            exit_2 = _crossed_under(prev_ms_mid, prev_ms_slow, mid, slow) and mid < slow

        self._prev_fast_mid_fast = fast
        self._prev_fast_mid_mid = mid
        self._prev_mid_slow_mid = mid
        self._prev_mid_slow_slow = slow
        return enter_1, exit_1, enter_2, exit_2

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _close_long(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _stop_hit(self, low: float) -> bool:
        """Long percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or not positions[0].is_long:
            # Net position without a long strategy record: exit rather than hold unprotected.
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
        self._exit_pending = False
        self._ema_fast.reset()
        self._ema_mid.reset()
        self._ema_slow.reset()
        self._prev_fast_mid_fast = None
        self._prev_fast_mid_mid = None
        self._prev_mid_slow_mid = None
        self._prev_mid_slow_slow = None
