from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _AdxDmi:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.adx = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        plus = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = plus + minus
        dx = abs(plus - minus) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self.adx = 100.0 * adx_r
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr.reset()
        self._plus.reset()
        self._minus.reset()
        self._adx.reset()
        self._prev_high = self._prev_low = self._prev_close = None
        self.adx = 0.0
        self._initialized = False


class _MacdStack:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.line = 0.0
        self.sig = 0.0

    @property
    def initialized(self) -> bool:
        return self._fast.initialized and self._slow.initialized and self._signal.initialized

    def update(self, close: float) -> None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return
        self.line = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(self.line)
        if self._signal.initialized:
            self.sig = float(self._signal.value)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.line = 0.0
        self.sig = 0.0


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.value: float | None = None
        self._up = True
        self._ep: float | None = None
        self._af = start
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        if self.value is None:
            self._up = close >= self._prev_close
            self.value = min(self._prev_low, low) if self._up else max(self._prev_high, high)
            self._ep = max(self._prev_high, high) if self._up else min(self._prev_low, low)
        else:
            assert self._ep is not None
            candidate = self.value + self._af * (self._ep - self.value)
            if self._up:
                candidate = min(candidate, self._prev_low, low)
                if low < candidate:
                    self._up = False
                    candidate = self._ep
                    self._ep = low
                    self._af = self.start
                elif high > self._ep:
                    self._ep = high
                    self._af = min(self.maximum, self._af + self.increment)
            else:
                candidate = max(candidate, self._prev_high, high)
                if high > candidate:
                    self._up = True
                    candidate = self._ep
                    self._ep = high
                    self._af = self.start
                elif low < self._ep:
                    self._ep = low
                    self._af = min(self.maximum, self._af + self.increment)
            self.value = candidate
        self._prev_high, self._prev_low, self._prev_close = high, low, close

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._up = True
        self._ep = None
        self._af = self.start
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None


STRATEGY_SLUG = "mfi-adx-macd-liquidity-scalp"


class MfiAdxMacdLiquidityScalpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 8
    ema_slow: PositiveInt = 100
    macd_fast: PositiveInt = 8
    macd_slow: PositiveInt = 13
    macd_signal: PositiveInt = 5
    obv_ema_length: PositiveInt = 55
    dmi_length: PositiveInt = 5
    adx_smooth: PositiveInt = 5
    adx_ema_length: PositiveInt = 3
    adx_threshold: PositiveFloat = 30.0
    mfi_bars_since_max: PositiveInt = 4
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 0.75
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfiAdxMacdLiquidityScalp(Strategy):
    """Market facilitation liquidity gate with ADX/MACD/OBV/PSAR trend scalp.

    FMZ index 3319 (Scalping-Strategy-Based-on-Market-Liquidity-and-Trend.md).
    Custom range/volume MFI green plus volume rise within 4 bars; ADX>30 above its EMA;
    MACD/OBV/EMA/PSAR/trend filters for long and short. Pine ``strategy.exit`` profit=100
    loss=75 ticks converted to 1.0%/0.75% bracket (4:3 ratio). Source ``period: 2h``.

    The net account holds one position. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. A reversal
    signal closes the open side reduce-only first and defers the new entry (with its
    bracket levels) until ``on_position_closed`` proves the account flat with no pending
    orders. An open position without recorded bracket levels (e.g. after a restart) gets
    them rebuilt from the actual average entry price; a net position without a strategy
    position record is closed through a persistent exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversals,
    bracket rebuild on restart and exit latch.
    """

    def __init__(self, config: MfiAdxMacdLiquidityScalpConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.05 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.05 and below 100")
        if not 0.05 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.05 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow))
        self._macd = _MacdStack(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._obv = 0.0
        self._obv_ema = ExponentialMovingAverage(int(config.obv_ema_length))
        self._adx = _AdxDmi(int(config.dmi_length), int(config.adx_smooth))
        self._adx_ema = ExponentialMovingAverage(int(config.adx_ema_length))
        self._psar = _ParabolicSar(0.09, 0.2, 0.2)
        self._prev_mfi = 0.0
        self._prev_volume = 0.0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._bars_since_mfi = 999
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and not self._ensure_brackets(is_long=is_long):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
        if in_position and self._bracket_hit(high, low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = is_short = False
            self._stop_price = self._take_profit_price = 0.0

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending() or (not long_sig and not short_sig):
            return

        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long_sig and not is_long:
            self._open(OrderSide.BUY, close, close * (1.0 - sl), close * (1.0 + tp))
        elif short_sig and not is_short:
            self._open(OrderSide.SELL, close, close * (1.0 + sl), close * (1.0 - tp))

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price, stop, take_profit)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = self._take_profit_price = 0.0
        if self._deferred_entry is None:
            return
        side, price, stop, take_profit = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._enter(side, price)

    def _ensure_brackets(self, *, is_long: bool) -> bool:
        """Rebuild missing bracket levels from the actual average entry price.

        Returns False when no strategy position record exists to anchor them.
        """
        if self._stop_price > 0.0 and self._take_profit_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if is_long:
            self._stop_price, self._take_profit_price = entry * (1.0 - sl), entry * (1.0 + tp)
        else:
            self._stop_price, self._take_profit_price = entry * (1.0 + sl), entry * (1.0 - tp)
        return True

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0
        hl2 = (high + low) / 2.0

        mfi = (high - low) / volume if volume > 0.0 else 0.0
        mfi_plus = mfi > self._prev_mfi if self._prev_volume > 0.0 else False
        vol_plus = volume > self._prev_volume if self._prev_volume > 0.0 else False
        mfi_green = mfi_plus and vol_plus
        if mfi_green:
            self._bars_since_mfi = 0
        else:
            self._bars_since_mfi += 1

        trend_plus = self._prev_high is not None and hl2 > self._prev_high
        trend_minus = self._prev_low is not None and hl2 < self._prev_low

        self._ema_fast.update_raw(hlc3)
        self._ema_slow.update_raw(close)
        self._macd.update(close)
        if self._prev_close is not None:
            if close >= self._prev_close:
                self._obv += volume
            elif close < self._prev_close:
                self._obv -= volume
        self._obv_ema.update_raw(self._obv)
        self._adx.update(high, low, close)
        if self._adx.initialized:
            self._adx_ema.update_raw(self._adx.adx)
        self._psar.update(high, low, close)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._macd.initialized
            and self._obv_ema.initialized
            and self._adx.initialized
            and self._adx_ema.initialized
            and self._psar.initialized
            and self._psar.value is not None
        ):
            adx_gate = (
                self._adx.adx > float(self.config.adx_threshold)
                and self._adx.adx > float(self._adx_ema.value)
                and self._bars_since_mfi <= int(self.config.mfi_bars_since_max)
            )
            long_core = (
                self._macd.line > self._macd.sig
                and self._obv > float(self._obv_ema.value)
                and float(self._ema_fast.value) > float(self._ema_slow.value)
                and self._psar.value < low
                and trend_plus
            )
            short_core = (
                self._macd.line < self._macd.sig
                and self._obv < float(self._obv_ema.value)
                and float(self._ema_fast.value) < float(self._ema_slow.value)
                and self._psar.value > high
                and trend_minus
            )
            long_sig = long_core and adx_gate
            short_sig = short_core and adx_gate

        self._prev_mfi = mfi
        self._prev_volume = volume
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._macd.reset()
        self._obv = 0.0
        self._obv_ema.reset()
        self._adx.reset()
        self._adx_ema.reset()
        self._psar.reset()
        self._prev_mfi = 0.0
        self._prev_volume = 0.0
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._bars_since_mfi = 999
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
