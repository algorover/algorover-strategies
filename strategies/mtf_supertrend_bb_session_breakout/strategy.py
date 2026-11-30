from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _PineCustomSupertrend:
    """Pine ``pine_supertrend`` with SMA-smoothed high/low mid and Wilder ATR."""

    def __init__(self, factor: float, atr_period: int, ma_length: int) -> None:
        self.factor = factor
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._high_sma = SimpleMovingAverage(ma_length)
        self._low_sma = SimpleMovingAverage(ma_length)
        self._lower_band: float | None = None
        self._upper_band: float | None = None
        self._super_trend: float | None = None
        self._direction = 1
        self._prev_close: float | None = None

    def update(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._high_sma.update_raw(high)
        self._low_sma.update_raw(low)
        self._atr.handle_bar(bar)
        if not self._high_sma.initialized or not self._low_sma.initialized or not self._atr.initialized:
            self._prev_close = close
            return None
        src = (float(self._high_sma.value) + float(self._low_sma.value)) / 2.0
        atr = float(self._atr.value)
        upper = src + self.factor * atr
        lower = src - self.factor * atr
        prev_lower = self._lower_band if self._lower_band is not None else lower
        prev_upper = self._upper_band if self._upper_band is not None else upper
        prev_close = self._prev_close if self._prev_close is not None else close
        lower = lower if lower > prev_lower or prev_close < prev_lower else prev_lower
        upper = upper if upper < prev_upper or prev_close > prev_upper else prev_upper
        prev_super = self._super_trend
        if prev_super is None:
            direction = 1
        elif prev_super == prev_upper:
            direction = -1 if close > upper else 1
        else:
            direction = 1 if close < lower else -1
        super_trend = lower if direction == -1 else upper
        self._lower_band = lower
        self._upper_band = upper
        self._super_trend = super_trend
        self._direction = direction
        self._prev_close = close
        return super_trend

    def reset(self) -> None:
        self._atr.reset()
        self._high_sma.reset()
        self._low_sma.reset()
        self._lower_band = None
        self._upper_band = None
        self._super_trend = None
        self._direction = 1
        self._prev_close = None


class _WilderSupertrend:
    """Pine ``ta.supertrend`` line value (lower band in uptrend, upper in downtrend)."""

    def __init__(self, factor: float, atr_period: int) -> None:
        self.factor = factor
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self._trend = 1
        self._prev_close: float | None = None

    def update(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            self._prev_close = close
            return None
        atr = float(self._atr.value)
        hl2 = (high + low) / 2.0
        up = hl2 - self.factor * atr
        down = hl2 + self.factor * atr
        prev_up = self._trend_up if self._trend_up is not None else up
        prev_down = self._trend_down if self._trend_down is not None else down
        prev_close = self._prev_close if self._prev_close is not None else close
        self._trend_up = max(up, prev_up) if prev_close > prev_up else up
        self._trend_down = min(down, prev_down) if prev_close < prev_down else down
        if close > prev_down:
            self._trend = 1
        elif close < prev_up:
            self._trend = -1
        self._prev_close = close
        return self._trend_up if self._trend == 1 else self._trend_down

    def reset(self) -> None:
        self._atr.reset()
        self._trend_up = None
        self._trend_down = None
        self._trend = 1
        self._prev_close = None


def _session_flags(ts_event: int) -> tuple[bool, bool]:
    dt = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)
    minutes = dt.hour * 60 + dt.minute
    in_session = (9 * 60 + 45) <= minutes <= (14 * 60 + 30)
    out_session = (15 * 60 + 15) <= minutes <= (15 * 60 + 30)
    return in_session, out_session


STRATEGY_SLUG = "mtf-supertrend-bb-session-breakout"


class MtfSupertrendBbSessionBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_st_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    slow_st_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    pine_st_factor: PositiveFloat = 3.0
    pine_st_atr_length: PositiveInt = 10
    pine_st_ma_length: PositiveInt = 75
    st_factor: PositiveFloat = 3.0
    st_atr_length: PositiveInt = 10
    bb_length: PositiveInt = 75
    bb_deviation: PositiveFloat = 2.5
    trend_ma_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSupertrendBbSessionBreakout(Strategy):
    """Multi-timeframe SuperTrend plus Bollinger breakout with session gates.

    FMZ index 5482 (跨时间框架超级趋势震荡突破策略Cross-Timeframe-SuperTrend-Breakout-Strategy.md).
    Long when close breaks BB upper with price above 1m custom and 5m SuperTrend and SMA21
    inside UTC 09:45–14:30; exit long when close drops below 5m SuperTrend. Mirror for shorts.
    Force flat during 15:15–15:30. Chart ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed hourly bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending; no entry on
    that path. A position without a strategy position record (for example after a restart)
    is closed.
    """

    def __init__(self, config: MtfSupertrendBbSessionBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.fast_st_bar_type = _derive_bar_type(config.instrument_id, config.fast_st_bar_spec)
        self.slow_st_bar_type = _derive_bar_type(config.instrument_id, config.slow_st_bar_spec)
        self._pine_st = _PineCustomSupertrend(
            float(config.pine_st_factor),
            int(config.pine_st_atr_length),
            int(config.pine_st_ma_length),
        )
        self._slow_st = _WilderSupertrend(float(config.st_factor), int(config.st_atr_length))
        self._ma21 = SimpleMovingAverage(int(config.trend_ma_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._fast_st_value: float | None = None
        self._slow_st_value: float | None = None
        self._long_open = False
        self._short_open = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.fast_st_bar_type, self.slow_st_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._route_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        self._route_bar(bar, trade=True)

    def _route_bar(self, bar: Bar, *, trade: bool) -> None:
        if bar.bar_type == self.fast_st_bar_type:
            self._fast_st_value = self._pine_st.update(bar)
        elif bar.bar_type == self.slow_st_bar_type:
            self._slow_st_value = self._slow_st.update(bar)
        elif bar.bar_type == self.signal_bar_type:
            self._advance_chart(bar, trade=trade)

    def _advance_chart(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        self._ma21.update_raw(close)
        self._closes.append(close)
        if not trade:
            return
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._risk_exit(bar):
            self._long_open = False
            self._short_open = False
            return
        if self._has_pending():
            return
        if (
            self._fast_st_value is None
            or self._slow_st_value is None
            or not self._ma21.initialized
            or len(self._closes) < int(self.config.bb_length)
        ):
            return

        mean = sum(self._closes) / len(self._closes)
        variance = sum((x - mean) ** 2 for x in self._closes) / len(self._closes)
        dev = sqrt(variance)
        upper = mean + float(self.config.bb_deviation) * dev
        lower = mean - float(self.config.bb_deviation) * dev
        ma21 = float(self._ma21.value)
        in_session, out_session = _session_flags(bar.ts_event)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        self._long_open = self._long_open or is_long
        self._short_open = self._short_open or is_short

        if out_session and (is_long or is_short or self._long_open or self._short_open):
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_open = False
            self._short_open = False
            return

        buy_signal = (
            close > upper
            and close > self._slow_st_value
            and close > self._fast_st_value
            and close > ma21
            and in_session
        )
        sell_signal = (
            close < lower
            and close < self._slow_st_value
            and close < self._fast_st_value
            and close < ma21
            and in_session
        )
        long_exit = close < self._slow_st_value
        short_exit = close > self._slow_st_value

        if buy_signal and not self._long_open and not is_long:
            if is_short:
                self._short_open = False
            self._reverse_to(OrderSide.BUY, close)
            self._long_open = True

        if self._long_open and long_exit and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._long_open = False

        if sell_signal and not self._short_open and not is_short:
            if is_long:
                self._long_open = False
            self._reverse_to(OrderSide.SELL, close)
            self._short_open = True

        if self._short_open and short_exit and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            self._short_open = False

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in (self.signal_bar_type, self.fast_st_bar_type, self.slow_st_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._pine_st.reset()
        self._slow_st.reset()
        self._ma21.reset()
        self._closes.clear()
        self._fast_st_value = None
        self._slow_st_value = None
        self._long_open = False
        self._short_open = False
