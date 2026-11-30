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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


STRATEGY_SLUG = "dual-ema-range-filter-trail"


class DualEmaRangeFilterTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    swing_period: PositiveInt = 20
    swing_multiplier: PositiveFloat = 3.5
    fast_ema_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 1.0
    trail_activation_pct: PositiveFloat = 1.0
    trail_offset_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualEmaRangeFilterTrail(Strategy):
    """Range Filter flip entries filtered by dual EMA with percent trail bracket.

    FMZ index 4772 (来自油管大神的双EMA均线策略.md). Executable Pine combines
    Range Filter ``CondIni`` flips with ``emaFast > emaSlow`` / candle color filters,
    enters only when flat, and attaches ``strategy.exit`` loss plus trailing stop.
    Pine point ``loss/trail_points/trail_offset=30`` on ETH are converted to 1% pct
    brackets for cross-asset use. Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one netting position, entered only when flat with
    no working orders and sized by the shared capital-fraction decision against
    the Runtime exposure snapshot. A loss or trailing stop hit latches reduce-only
    closes (cancelling working orders) until the strategy is flat with no orders.
    """

    def __init__(self, config: DualEmaRangeFilterTrailConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        if not 0.0 < config.trail_offset_pct < 100.0:
            raise ValueError("trail_offset_pct must be in (0, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.fast_ema_period))
        self._ema_slow = ExponentialMovingAverage(int(config.slow_ema_period))
        self._prev_src: float | None = None
        self._avrng_ema: float | None = None
        self._ac_ema: float | None = None
        self._filt: float | None = None
        self._prev_filt: float | None = None
        self._fdir = 0.0
        self._cond_ini = 0
        self._entry_price: float | None = None
        self._stop_price: float | None = None
        self._trail_active = False
        self._extreme_since_entry: float | None = None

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
        prior_cond_ini = self._cond_ini
        ready = self._advance(bar, trade=True)
        if not ready:
            return

        trade_id = self.config.instrument_id
        if self._exit_pending:
            self._continue_exit()
            return
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            if self._manage_bracket(is_long=is_long, high=high, low=low):
                return

        if self._has_pending():
            return

        filt = self._filt
        ema_fast = self._ema_fast.value
        ema_slow = self._ema_slow.value
        if filt is None or ema_fast is None or ema_slow is None:
            return

        upward = self._fdir == 1.0
        downward = self._fdir == -1.0
        src = close
        long_cond = src > filt and upward
        short_cond = src < filt and downward
        long_sig = long_cond and prior_cond_ini == -1
        short_sig = short_cond and prior_cond_ini == 1
        buy = long_sig and ema_fast > ema_slow and close > open_ and close > ema_fast
        sell = short_sig and ema_fast < ema_slow and close < open_ and close < ema_fast

        if buy and not is_long and not is_short:
            if self._enter(OrderSide.BUY, close):
                self._arm_bracket(entry=close, is_long=True)
        elif sell and not is_long and not is_short:
            if self._enter(OrderSide.SELL, close):
                self._arm_bracket(entry=close, is_long=False)

    def _manage_bracket(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._entry_price is None:
            pos = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if pos:
                self._entry_price = float(pos[0].avg_px_open)
                self._arm_bracket(entry=self._entry_price, is_long=is_long)
            else:
                return False

        entry = self._entry_price
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        act_pct = float(self.config.trail_activation_pct) / 100.0
        off_pct = float(self.config.trail_offset_pct) / 100.0

        if is_long:
            hard_stop = entry * (1.0 - stop_pct)
            if self._stop_price is None:
                self._stop_price = hard_stop
            if high >= entry * (1.0 + act_pct):
                self._trail_active = True
            if self._trail_active:
                self._extreme_since_entry = (
                    high if self._extreme_since_entry is None else max(self._extreme_since_entry, high)
                )
                trail_stop = self._extreme_since_entry * (1.0 - off_pct)
                self._stop_price = max(self._stop_price, trail_stop, hard_stop)
            if self._stop_price is not None and low <= self._stop_price:
                self._clear_bracket()
                self._exit_pending = True
                self._continue_exit()
                return True
        else:
            hard_stop = entry * (1.0 + stop_pct)
            if self._stop_price is None:
                self._stop_price = hard_stop
            if low <= entry * (1.0 - act_pct):
                self._trail_active = True
            if self._trail_active:
                self._extreme_since_entry = (
                    low if self._extreme_since_entry is None else min(self._extreme_since_entry, low)
                )
                trail_stop = self._extreme_since_entry * (1.0 + off_pct)
                self._stop_price = min(self._stop_price, trail_stop, hard_stop)
            if self._stop_price is not None and high >= self._stop_price:
                self._clear_bracket()
                self._exit_pending = True
                self._continue_exit()
                return True
        return False

    def _continue_exit(self) -> None:
        """Cancel working orders and close reduce-only until flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _arm_bracket(self, *, entry: float, is_long: bool) -> None:
        self._entry_price = entry
        self._trail_active = False
        self._extreme_since_entry = entry
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            self._stop_price = entry * (1.0 - stop_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)

    def _clear_bracket(self) -> None:
        self._entry_price = None
        self._stop_price = None
        self._trail_active = False
        self._extreme_since_entry = None

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        src = bar.close.as_double()
        self._ema_fast.update_raw(src)
        self._ema_slow.update_raw(src)
        n = int(self.config.swing_period)
        qty = float(self.config.swing_multiplier)
        if self._prev_src is not None:
            self._avrng_ema = ema_next(self._avrng_ema, abs(src - self._prev_src), n)
            if self._avrng_ema is not None:
                wper = n * 2 - 1
                self._ac_ema = ema_next(self._ac_ema, self._avrng_ema, wper)
        if self._ac_ema is None or not self._ema_fast.initialized or not self._ema_slow.initialized:
            self._prev_src = src
            return False

        rng = self._ac_ema * qty
        prev_filt_lag = self._prev_filt if self._prev_filt is not None else src
        filt1 = self._filt if self._filt is not None else src
        if src - rng > prev_filt_lag:
            filt1 = src - rng
        if src + rng < prev_filt_lag:
            filt1 = src + rng
        self._prev_filt = self._filt
        self._filt = filt1
        if self._prev_filt is not None:
            if filt1 > self._prev_filt:
                self._fdir = 1.0
            elif filt1 < self._prev_filt:
                self._fdir = -1.0
        upward = self._fdir == 1.0
        downward = self._fdir == -1.0
        long_cond = src > filt1 and upward
        short_cond = src < filt1 and downward
        if long_cond:
            self._cond_ini = 1
        elif short_cond:
            self._cond_ini = -1
        self._prev_src = src
        return trade and self._prev_filt is not None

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
        return True

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_src = None
        self._avrng_ema = None
        self._ac_ema = None
        self._filt = None
        self._prev_filt = None
        self._fdir = 0.0
        self._cond_ini = 0
        self._clear_bracket()
        self._exit_pending = False
        self._ema_fast.reset()
        self._ema_slow.reset()
