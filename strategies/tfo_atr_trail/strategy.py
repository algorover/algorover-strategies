from __future__ import annotations

import math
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


STRATEGY_SLUG = "tfo-atr-trail"


def long_stop_loss_hit(low: float, average: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar low reached the percent stop below the average fill.

    Compared scaled by 100 so an exact boundary touch is not lost to float rounding.
    """
    if average <= 0.0:
        return False
    return low * 100.0 <= average * (100.0 - stop_loss_pct)


class _TrendFlexOscillator:
    """Ehlers Trend Flex Oscillator from the FMZ Pine source."""

    def __init__(self, period_ss: float, period_trend_flex: int, period_ema: int) -> None:
        self.period_trend_flex = period_trend_flex
        sqrt2xpi = math.sqrt(8.0) * math.asin(1.0)
        alpha = sqrt2xpi / period_ss
        beta = math.exp(-alpha)
        gamma = -beta * beta
        delta = 2.0 * beta * math.cos(alpha)
        self._coef = 1.0 - delta - gamma
        self._delta = delta
        self._gamma = gamma
        self._zeta = 2.0 / (period_ema + 1.0)
        self._prev_series: float | None = None
        self._ss_prev1 = 0.0
        self._ss_prev2 = 0.0
        self._ss_hist: deque[float] = deque(maxlen=period_trend_flex + 1)
        self._ema = 0.0
        self._initialized = False
        self.value: float | None = None
        self.prev_value: float | None = None

    def update(self, series: float) -> None:
        if self.value is not None:
            self.prev_value = self.value
        prev_series = series if self._prev_series is None else self._prev_series
        super_smooth = (
            self._coef * (series + prev_series) * 0.5
            + self._delta * self._ss_prev1
            + self._gamma * self._ss_prev2
        )
        self._prev_series = series
        self._ss_prev2 = self._ss_prev1
        self._ss_prev1 = super_smooth
        self._ss_hist.append(super_smooth)
        total = 0.0
        current = self._ss_hist[-1]
        for lag in range(1, self.period_trend_flex + 1):
            lagged = self._ss_hist[-1 - lag] if len(self._ss_hist) > lag else 0.0
            total += current - lagged
        epsilon = total / self.period_trend_flex
        self._ema = self._zeta * epsilon * epsilon + (1.0 - self._zeta) * self._ema
        self.value = 0.0 if self._ema == 0.0 else epsilon / math.sqrt(self._ema)
        if len(self._ss_hist) >= self.period_trend_flex:
            self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._prev_series = None
        self._ss_prev1 = self._ss_prev2 = 0.0
        self._ss_hist.clear()
        self._ema = 0.0
        self._initialized = False
        self.value = self.prev_value = None


class TfoAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 18
    buy_volatility: float = 3.0
    sell_volatility: float = 13.0
    tfo_upper: float = 1.2
    tfo_lower: float = -0.9
    trendflex_period: PositiveInt = 14
    supersmoother_period: float = 8.0
    post_smooth: PositiveInt = 33
    hold_loss_pct: float = 0.0
    trail_arm_pct: PositiveFloat = 15.0
    trail_offset_pct: PositiveFloat = 20.0
    allow_strategy_exit: bool = True
    use_trailing_stop: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 40
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TfoAtrTrail(Strategy):
    """Long-only FMZ port: Ehlers TFO reversal entries with EMA-ATR volatility gate.

    Pine uses EMA-smoothed true range (not Wilder ATR) for the volatility spread.
    Pyramiding up to 15 cash entries is replaced by a single ``notional_fraction``
    market leg. Pine mintick trailing offsets become percent-of-price trail distance;
    the 15% arm threshold matches ``trail_price = avg * (1 + arm)``.

    2026-08-12: Use prior-bar TFO and same-bar volatility for entry/exit gates.

    Changelog 2026-09-26: Strategy Refactor V3. The single long entry is sized by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (open position and reserved opening orders); ``order_fraction`` replaces the
    account-balance ``notional_fraction``. The source has no loss exit (the trail arms
    only after a 15% gain), so ``stop_loss_pct`` from the actual average fill is checked
    on completed bars, including for a position found after a restart; it cancels open
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: TfoAtrTrailConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tfo = _TrendFlexOscillator(
            config.supersmoother_period,
            config.trendflex_period,
            config.post_smooth,
        )
        self._tr_ema = ExponentialMovingAverage(config.atr_length)
        self._ema_atr = ExponentialMovingAverage(config.atr_length)
        self._prev_close: float | None = None
        self._volatility: float | None = None
        self._entry_price = 0.0
        self._trail_armed = False
        self._trail_peak = 0.0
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_tfo = self._tfo.value
        self._update(bar)
        in_position = self.portfolio.is_net_long(self.config.instrument_id)
        stop_now = in_position and long_stop_loss_hit(
            bar.low.as_double(),
            self._average_entry() or 0.0,
            float(self.config.stop_loss_pct),
        )
        if stop_now or self._exit_pending:
            if self._latch_exit(in_position) or stop_now:
                return
        if (
            prev_tfo is None
            or self._volatility is None
            or not self._tfo.initialized
            or not self._tr_ema.initialized
            or self._has_pending()
        ):
            return
        close = bar.close.as_double()
        tfo = self._tfo.value
        volatility = self._volatility
        assert tfo is not None and volatility is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            entry = self._average_entry() or self._entry_price
            if entry > 0.0:
                profit_pct = (close - entry) / entry * 100.0
                arm_level = entry * (1.0 + float(self.config.trail_arm_pct) / 100.0)
                if self.config.use_trailing_stop and close >= arm_level:
                    self._trail_armed = True
                    self._trail_peak = max(self._trail_peak, close)
                if self._trail_armed:
                    self._trail_peak = max(self._trail_peak, close)
                    trail_stop = self._trail_peak * (
                        1.0 - float(self.config.trail_offset_pct) / 100.0
                    )
                    if close <= trail_stop:
                        self._flatten()
                        return
            tfo_sell = (
                prev_tfo >= float(self.config.tfo_upper)
                and tfo < float(self.config.tfo_upper)
            )
            acceptable = profit_pct > float(self.config.hold_loss_pct) if entry > 0.0 else True
            if (
                self.config.allow_strategy_exit
                and tfo_sell
                and volatility > float(self.config.sell_volatility)
                and acceptable
            ):
                self._flatten()
            return
        tfo_buy = (
            tfo < float(self.config.tfo_lower)
            and prev_tfo < tfo
            and volatility > float(self.config.buy_volatility)
        )
        if tfo_buy:
            self._enter(close)

    def _update(self, bar: Bar) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = close if self._prev_close is None else self._prev_close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        self._prev_close = close
        self._tr_ema.update_raw(tr)
        if self._tr_ema.initialized:
            atr_val = self._tr_ema.value
            self._ema_atr.update_raw(atr_val)
            if self._ema_atr.initialized and self._ema_atr.value != 0.0:
                self._volatility = 100.0 * (atr_val - self._ema_atr.value) / self._ema_atr.value
        self._tfo.update(close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._entry_price = 0.0
        self._trail_armed = False
        self._trail_peak = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._trail_armed = False
        self._trail_peak = 0.0

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._entry_price = price
        self._trail_armed = False
        self._trail_peak = price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        """Size the entry from the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self._tfo.reset()
        self._tr_ema.reset()
        self._ema_atr.reset()
        self._prev_close = None
        self._volatility = None
        self._entry_price = 0.0
        self._trail_armed = False
        self._trail_peak = 0.0
        self._exit_pending = False
