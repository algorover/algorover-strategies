from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

from collections import deque

from nautilus_trader.indicators import AverageTrueRange, MovingAverageType

STRATEGY_SLUG = "htf-macd-mfi-filter-long"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._prev: float | None = None
        self._pending: list[float] = []
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        delta = src - self._prev
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if not self.initialized:
            self._pending.append((gain, loss))
            if len(self._pending) < self.length:
                self._prev = src
                return
            self._avg_gain = sum(g for g, _ in self._pending) / self.length
            self._avg_loss = sum(l for _, l in self._pending) / self.length
            self._pending.clear()
            self.initialized = True
        else:
            self._avg_gain = ((self.length - 1) * self._avg_gain + gain) / self.length
            self._avg_loss = ((self.length - 1) * self._avg_loss + loss) / self.length
        if self._avg_loss <= 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev = src

    def reset(self) -> None:
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._prev = None
        self._pending.clear()
        self.value = 50.0
        self.initialized = False


class HtfMacdMfiFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ribbon_period: PositiveInt = 39
    fast_length: PositiveInt = 7
    slow_length: PositiveInt = 23
    signal_length: PositiveInt = 10
    mfi_length: PositiveInt = 15
    mfi_lower: PositiveFloat = 12.0
    trend_ma_length: PositiveInt = 3
    rsi_length: PositiveInt = 34
    rsi_buy_below: PositiveFloat = 50.0
    use_trend_filter: bool = True
    use_rsi_filter: bool = True
    take_profit_pct: PositiveFloat = 1.0
    trailing_stop_pct: PositiveFloat = 1.3
    stop_atr_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 40
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HtfMacdMfiFilterLong(Strategy):
    """HTF MACD/MFI filtered long with ATR stop, TP and trail.

    FMZ index 5210 (Customizable-Non-Repainting-HTF-MACD-MFI-Scalable-Bot-Strategy.md).
    Long when ribbon uptrend (SMA<EMA) and ``(macd cross signal OR mfi cross lower
    with UT)`` plus optional SMA/RSI filters. Exits: percent TP, percent trail from
    peak, and close below entry minus ATR multiple recomputed each bar (Pine
    ``SL_floating_long``). Pine ``res=5`` → ``5-MINUTE-LAST-EXTERNAL``.
    Review 2026-08-20: refresh floating ATR stop from ``entry_price - multiplier * atr``
    every bar, not only at entry.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the legacy 100%-equity / notional_fraction
    sizing). A triggered exit cancels open orders and closes reduce-only through a latch
    until flat with nothing pending. After a restart without exit state the entry price,
    peak and take-profit are rebuilt from the actual average entry price; a net position
    without a strategy position record is closed through the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    rebuild.
    """

    def __init__(self, config: HtfMacdMfiFilterLongConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.trailing_stop_pct < 100:
            raise ValueError("trailing_stop_pct must be at least 0.1 and below 100")
        if config.take_profit_pct < 0.1:
            raise ValueError("take_profit_pct must be at least 0.1")
        if config.stop_atr_multiplier < 0.1:
            raise ValueError("stop_atr_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._closes: deque[float] = deque(maxlen=max(int(config.ribbon_period), int(config.trend_ma_length)) + 2)
        self._ema_ribbon: float | None = None
        self._sma_ribbon_sum = 0.0
        self._sma_ribbon_window: deque[float] = deque(maxlen=int(config.ribbon_period))
        self._trend_sma_window: deque[float] = deque(maxlen=int(config.trend_ma_length))
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._signal_ema: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._pos_flow_window: deque[float] = deque(maxlen=int(config.mfi_length))
        self._neg_flow_window: deque[float] = deque(maxlen=int(config.mfi_length))
        self._prev_mfi_source: float | None = None
        self._prev_mfi: float | None = None
        self._entry_price = 0.0
        self._peak_close = 0.0
        self._stop_level = 0.0
        self._take_profit = 0.0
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
        was_long = self.portfolio.is_net_long(self.config.instrument_id)
        entry_long = self._advance(bar, trade=not was_long)
        self._act(entry_long, was_long, bar)

    def _act(self, entry_long: bool, was_long: bool, bar: Bar) -> None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        exit_hit = was_long and self._exit_hit(high=high, close=close)
        if exit_hit:
            self._clear_exit_state()
        if self._exit_pending or exit_hit:
            if self._latch_exit(was_long):
                return
            was_long = False
        if was_long or self._has_pending() or not entry_long:
            return
        self._enter(close)

    def _exit_hit(self, *, high: float, close: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        if self._entry_price <= 0.0:
            # Restart without exit state: rebuild from the actual average entry price.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry
            self._peak_close = entry
            self._take_profit = entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
            self._stop_level = 0.0
        self._peak_close = max(self._peak_close, close)
        if self._entry_price > 0.0 and self._atr.initialized:
            self._stop_level = self._entry_price - float(
                self.config.stop_atr_multiplier
            ) * float(self._atr.value)
        trail = self._peak_close * (1.0 - float(self.config.trailing_stop_pct) / 100.0)
        return close < self._stop_level or close < trail or high >= self._take_profit

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        hlc3 = (high + low + close) / 3.0

        self._closes.append(close)
        self._sma_ribbon_window.append(close)
        self._trend_sma_window.append(close)
        self._ema_ribbon = _ema_next(self._ema_ribbon, close, int(self.config.ribbon_period))
        self._fast_ema = _ema_next(self._fast_ema, close, int(self.config.fast_length))
        self._slow_ema = _ema_next(self._slow_ema, close, int(self.config.slow_length))
        self._atr.update_raw(high, low, close)
        self._rsi.update(close)

        macd = float(self._fast_ema or close) - float(self._slow_ema or close)
        self._signal_ema = _ema_next(self._signal_ema, macd, int(self.config.signal_length))

        if self._prev_mfi_source is not None:
            change = hlc3 - self._prev_mfi_source
            pos = volume * hlc3 if change > 0.0 else 0.0
            neg = volume * hlc3 if change < 0.0 else 0.0
            self._pos_flow_window.append(pos)
            self._neg_flow_window.append(neg)
        self._prev_mfi_source = hlc3

        entry = False
        if (
            trade
            and len(self._sma_ribbon_window) == int(self.config.ribbon_period)
            and self._ema_ribbon is not None
            and self._signal_ema is not None
            and self._rsi.initialized
            and self._atr.initialized
            and len(self._pos_flow_window) == int(self.config.mfi_length)
        ):
            sma_ribbon = sum(self._sma_ribbon_window) / len(self._sma_ribbon_window)
            ut = sma_ribbon < float(self._ema_ribbon)
            if not ut:
                self._prev_macd = macd
                self._prev_signal = float(self._signal_ema)
                pos_sum = sum(self._pos_flow_window)
                neg_sum = sum(self._neg_flow_window)
                mf = 100.0 if neg_sum <= 0.0 else 100.0 - 100.0 / (1.0 + pos_sum / neg_sum)
                self._prev_mfi = mf
                return False

            trend_ok = (
                not self.config.use_trend_filter
                or (
                    len(self._trend_sma_window) == int(self.config.trend_ma_length)
                    and close
                    > sum(self._trend_sma_window) / len(self._trend_sma_window)
                )
            )
            rsi_ok = not self.config.use_rsi_filter or self._rsi.value < float(
                self.config.rsi_buy_below
            )
            macd_cross = (
                self._prev_macd is not None
                and self._prev_signal is not None
                and _crossed_over(
                    self._prev_macd,
                    self._prev_signal,
                    macd,
                    float(self._signal_ema),
                )
            )
            pos_sum = sum(self._pos_flow_window)
            neg_sum = sum(self._neg_flow_window)
            mf = 100.0 if neg_sum <= 0.0 else 100.0 - 100.0 / (1.0 + pos_sum / neg_sum)
            mfi_cross = (
                self._prev_mfi is not None
                and _crossed_over(self._prev_mfi, float(self.config.mfi_lower), mf, float(self.config.mfi_lower))
                and ut
            )
            entry = ut and trend_ok and rsi_ok and (macd_cross or mfi_cross)

        self._prev_macd = macd
        self._prev_signal = float(self._signal_ema) if self._signal_ema is not None else None
        if len(self._pos_flow_window) == int(self.config.mfi_length):
            pos_sum = sum(self._pos_flow_window)
            neg_sum = sum(self._neg_flow_window)
            self._prev_mfi = (
                100.0 if neg_sum <= 0.0 else 100.0 - 100.0 / (1.0 + pos_sum / neg_sum)
            )
        return entry

    def _enter(self, close: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = close
        self._peak_close = close
        self._take_profit = close * (1.0 + float(self.config.take_profit_pct) / 100.0)
        self._stop_level = self._entry_price - float(self.config.stop_atr_multiplier) * float(
            self._atr.value
        )
        return True

    def _clear_exit_state(self) -> None:
        self._entry_price = 0.0
        self._peak_close = 0.0
        self._stop_level = 0.0
        self._take_profit = 0.0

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

    # --- Strategy Refactor V3 order handling ------------------------------------------

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._atr.reset()
        self._rsi.reset()
        self._closes.clear()
        self._ema_ribbon = None
        self._sma_ribbon_window.clear()
        self._trend_sma_window.clear()
        self._fast_ema = None
        self._slow_ema = None
        self._signal_ema = None
        self._prev_macd = None
        self._prev_signal = None
        self._pos_flow_window.clear()
        self._neg_flow_window.clear()
        self._prev_mfi_source = None
        self._prev_mfi = None
        self._entry_price = 0.0
        self._peak_close = 0.0
        self._stop_level = 0.0
        self._take_profit = 0.0
        self._exit_pending = False
