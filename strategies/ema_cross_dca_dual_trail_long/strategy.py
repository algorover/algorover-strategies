from __future__ import annotations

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-cross-dca-dual-trail-long"
MAX_LEGS = 3


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCrossDcaDualTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_ema_length: PositiveInt = 21
    trail_stop_pct: PositiveFloat = 8.0
    lock_in_trigger_pct: PositiveFloat = 2.5
    lock_in_trail_pct: PositiveFloat = 1.5
    use_atr_spacing: bool = True
    atr_length: PositiveInt = 14
    atr_so1_mult: PositiveFloat = 1.2
    atr_so2_mult: PositiveFloat = 2.5
    fallback_so1_pct: PositiveFloat = 4.0
    fallback_so2_pct: PositiveFloat = 8.0
    cooldown_bars: PositiveInt = 4
    so1_size_multiplier: PositiveFloat = 1.25
    so2_size_multiplier: PositiveFloat = 1.75
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaCrossDcaDualTrailLong(Strategy):
    """EMA cross long-only DCA with dual trailing stops.

    FMZ index 4635 (指数移动平均交叉智能定投链式止损跟踪系统-EMA-Crossover-Smart-DCA-with-
    Dual-Trailing-Stop-System.md). Base long on ``crossover(fastEMA, slowEMA)``; up to two
    safety adds on ATR or percent drawdown from base entry; exit on standard trail, profit
    lock-in trail, or ``crossunder(fast, slow)``. Source backtest ``period:1d`` vs title/inputs
    tuned for 1H → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (V3): at most three cross-event legs (base, SO1, SO2), each
    sized once by the shared capital-fraction decision against the Runtime exposure
    snapshot. The base leg is ``order_fraction`` of ``initial_capital x leverage``; the
    safety legs apply ``so1_size_multiplier`` / ``so2_size_multiplier`` (source USD legs
    0.25 / 0.3125 / 0.4375). The static invariant
    ``order_fraction x (1 + so1 + so2) <= max_total_exposure_fraction`` is validated at
    construction. Trailing, lock-in and crossunder exits cancel orders and latch
    reduce-only closes of the actual position until flat with no pending orders. After a
    restart with a position and no cycle state, the standard trail is rebuilt from the
    actual average fill and no further safety legs are added.
    """

    def __init__(self, config: EmaCrossDcaDualTrailLongConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        legs_total = config.order_fraction * (
            1.0 + config.so1_size_multiplier + config.so2_size_multiplier
        )
        if legs_total > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("all three DCA legs must fit inside max_total_exposure_fraction")
        if not 0.1 <= config.trail_stop_pct < 100.0:
            raise ValueError("trail_stop_pct must be in [0.1, 100)")
        if not 0.1 <= config.lock_in_trail_pct < 100.0:
            raise ValueError("lock_in_trail_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._bar_count = 0
        self._last_base_bar = -10_000
        self._base_entry_price = 0.0
        self._open_legs = 0
        self._highest = 0.0
        self._lock_in_active = False
        self._lock_in_peak = 0.0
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
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        buy_sig, sell_sig = self._advance(bar, trade=True)

        if is_long:
            if self._highest <= 0.0:
                self._restore_after_restart()
            self._highest = max(self._highest, close) if self._highest > 0.0 else close
            avg_entry = self._average_entry() or self._base_entry_price
            trail_frac = float(self.config.trail_stop_pct) / 100.0
            trail_stop = self._highest * (1.0 - trail_frac)
            stop_hit = close < trail_stop
            lock_hit = False
            if avg_entry > 0.0 and close >= avg_entry * (1.0 + float(self.config.lock_in_trigger_pct) / 100.0):
                self._lock_in_active = True
            if self._lock_in_active:
                self._lock_in_peak = max(self._lock_in_peak, close) if self._lock_in_peak > 0.0 else close
                lock_stop = self._lock_in_peak * (1.0 - float(self.config.lock_in_trail_pct) / 100.0)
                lock_hit = close < lock_stop
            if stop_hit or lock_hit or sell_sig:
                self._reset_cycle()
                self._latch_exit()
                return

            if self._base_entry_price > 0.0 and self._open_legs < MAX_LEGS:
                so1_price, so2_price = self._safety_triggers()
                if self._open_legs == 1 and so1_price > 0.0 and close <= so1_price:
                    if self._enter_leg(float(self.config.so1_size_multiplier), close):
                        self._open_legs = 2
                elif self._open_legs == 2 and so2_price > 0.0 and close <= so2_price:
                    if self._enter_leg(float(self.config.so2_size_multiplier), close):
                        self._open_legs = 3
            return

        in_cooldown = (self._bar_count - self._last_base_bar) < int(self.config.cooldown_bars)
        if buy_sig and not in_cooldown:
            if self._enter_leg(1.0, close):
                self._base_entry_price = close
                self._last_base_bar = self._bar_count
                self._open_legs = 1
                self._highest = close
                self._lock_in_active = False
                self._lock_in_peak = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.handle_bar(bar)
        buy_sig = sell_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            if self._prev_fast is not None and self._prev_slow is not None:
                buy_sig = _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
                sell_sig = _crossed_under(self._prev_fast, self._prev_slow, fast, slow)
        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        if trade:
            self._bar_count += 1
        return buy_sig, sell_sig

    def _safety_triggers(self) -> tuple[float, float]:
        base = self._base_entry_price
        if base <= 0.0:
            return 0.0, 0.0
        if self.config.use_atr_spacing and self._atr.initialized:
            atr = float(self._atr.value)
            so1 = base - atr * float(self.config.atr_so1_mult)
            so2 = base - atr * float(self.config.atr_so2_mult)
            return so1, so2
        so1 = base * (1.0 - float(self.config.fallback_so1_pct) / 100.0)
        so2 = base * (1.0 - float(self.config.fallback_so2_pct) / 100.0)
        return so1, so2

    def _reset_cycle(self) -> None:
        self._base_entry_price = 0.0
        self._open_legs = 0
        self._highest = 0.0
        self._lock_in_active = False
        self._lock_in_peak = 0.0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _restore_after_restart(self) -> None:
        """Rebuild the standard trail from the actual average fill; add no further legs."""
        average = self._average_entry() or 0.0
        self._highest = average
        self._open_legs = MAX_LEGS
        self._lock_in_active = False
        self._lock_in_peak = 0.0

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _enter_leg(self, size_multiplier: float, price: float) -> bool:
        quantity = self._qty(price, size_multiplier)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float, size_multiplier: float = 1.0):
        """Size one DCA leg from the Runtime snapshot; never assume zero exposure."""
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
                strategy_size_multiplier=size_multiplier,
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
                "strategy_size_multiplier": size_multiplier,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._bar_count = 0
        self._last_base_bar = -10_000
        self._reset_cycle()
        self._exit_pending = False
