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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._highs.append(high)
            self._lows.append(low)
            self._closes.append(close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        return sar

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


STRATEGY_SLUG = "ha-ema-rsi-sar-swing-stop-flip"


class HaEmaRsiSarSwingStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 600
    rsi_period: PositiveInt = 42
    swing_high_length: PositiveInt = 30
    swing_low_length: PositiveInt = 30
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    rsi_long_level: float = 50.0
    rsi_short_level: float = 50.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HaEmaRsiSarSwingStopFlip(Strategy):
    """HA EMA/RSI filter with SAR reversal entries and swing-width stop.

    FMZ index 4516 (Parabolic-Period-and-Bollinger-Band-Combined-Moving-Stop-Loss-
    Strategy.md). Title mentions Bollinger Bands; executable Pine has none. Long when
    HA close is above EMA, RSI > 50, and previous HA close is above current SAR but
    below previous SAR; short is the inverse. Entries only while flat. Stop is
    average entry times one minus the entry-bar swing risk
    ``(close - lowest(HA, swing)) / close``. Profit ``strategy.close`` when previous
    HA close is on the far side of SAR and regular close is in profit. HA close is
    computed from regular OHLC (no HA catalog bars). Source ``period: 3h`` is not
    on Binance klines → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths scaled ×3
    (EMA 200→600, RSI 14→42, swing 10→30). SAR AF values are unchanged.

    Opening orders (only while flat) go through the shared managed capital-fraction
    decision with the Runtime exposure snapshot. The source swing-width stop is kept;
    because its entry-bar risk lives in memory and can be zero, an added
    ``stop_loss_pct`` backstop (not in the source) from the actual average entry price
    is always active and survives a restart. Stop, profit and unrecorded-position exits
    latch: cancel open orders and keep closing reduce-only until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct backstop
    and exit latch.
    """

    def __init__(self, config: HaEmaRsiSarSwingStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        swing = max(int(config.swing_high_length), int(config.swing_low_length))
        self._ha_closes: deque[float] = deque(maxlen=swing + 2)
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._ha_open: float | None = None
        self._ha_close: float | None = None
        self._prev_sar: float | None = None
        self._risk_long = 0.0
        self._risk_short = 0.0
        self._stop_price = 0.0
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
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None:
            return
        close, high, low, long_cond, short_cond, swing_high, swing_low, prev_ha, sar = state
        avg = self._average_entry_price()
        profit_exit = avg is not None and (
            (is_long and prev_ha < sar and close > avg)
            or (is_short and prev_ha > sar and close < avg)
        )
        if profit_exit:
            self._latch_exit(True)
            return
        if in_position or self._has_pending():
            return
        if long_cond:
            self._risk_long = (close - swing_low) / close if close > 0.0 else 0.0
            self._enter(OrderSide.BUY, close)
        elif short_cond:
            self._risk_short = (swing_high - close) / close if close > 0.0 else 0.0
            self._enter(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._clear_stops()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source swing stop plus the stop_loss_pct backstop from the cached average fill."""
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
            if self._risk_long > 0.0:
                self._stop_price = entry * (1.0 - self._risk_long)
                if low <= self._stop_price:
                    return True
            return low * 100.0 <= entry * (100.0 - pct)
        if self._risk_short > 0.0:
            self._stop_price = entry * (1.0 + self._risk_short)
            if high >= self._stop_price:
                return True
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ha_close = (open_px + high + low + close) / 4.0
        if self._ha_open is None or self._ha_close is None:
            ha_open = (open_px + close) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        prev_ha = self._ha_close
        prev_sar = self._prev_sar
        self._ha_open = ha_open
        self._ha_close = ha_close
        self._ha_closes.append(ha_close)
        self._ema.update_raw(ha_close)
        self._rsi.update_raw(ha_close)
        sar = self._sar.update(high, low, close)
        self._prev_sar = sar
        if (
            not self._ema.initialized
            or not self._rsi.initialized
            or sar is None
            or prev_ha is None
            or prev_sar is None
        ):
            return None
        swing_n = int(self.config.swing_high_length)
        swing_m = int(self.config.swing_low_length)
        if len(self._ha_closes) < max(swing_n, swing_m):
            return None
        ha_list = list(self._ha_closes)
        swing_high = max(ha_list[-swing_n:])
        swing_low = min(ha_list[-swing_m:])
        ema = float(self._ema.value)
        rsi = float(self._rsi.value)
        long_cond = (
            ha_close > ema
            and rsi > float(self.config.rsi_long_level)
            and prev_ha > sar
            and prev_ha < prev_sar
        )
        short_cond = (
            ha_close < ema
            and rsi < float(self.config.rsi_short_level)
            and prev_ha < sar
            and prev_ha > prev_sar
        )
        if not trade:
            return None
        return close, high, low, long_cond, short_cond, swing_high, swing_low, prev_ha, sar

    def _clear_stops(self) -> None:
        self._stop_price = 0.0
        self._risk_long = 0.0
        self._risk_short = 0.0

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._ha_closes.clear()
        self._ema.reset()
        self._rsi.reset()
        self._sar.reset()
        self._ha_open = None
        self._ha_close = None
        self._prev_sar = None
        self._clear_stops()
        self._exit_pending = False
