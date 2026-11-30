from __future__ import annotations

from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


STRATEGY_SLUG = "rsi-macd-volume-ma-swing-flip"


class RsiMacdVolumeMaSwingFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 60
    rsi_period: PositiveInt = 42
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast_length: PositiveInt = 36
    macd_slow_length: PositiveInt = 78
    macd_signal_length: PositiveInt = 27
    volume_ma_period: PositiveInt = 60
    volume_threshold_pct: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 1.0
    slippage_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMacdVolumeMaSwingFlip(Strategy):
    """RSI, MACD, volume and SMA swing entries with same-day exit gate.

    FMZ index 5459 (趋势顺势RSI波动捕捉策略Trend-Riding-RSI-Swing-Capture-Strategy.md).
    Long when volume exceeds threshold, RSI below overbought, and price/MACD
    alignment; short mirrored. Exits on MA cross, RSI extreme, or percent stop
    once a new weekday begins after entry. Source ``period: 3h`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); bar-count lengths scaled ×3.
    2026-08-21 review: rescale MA/RSI/MACD/volume periods for 3h→1h; block
    exits on entry-signal bars like Pine ``last_trade_day`` gate.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; a reversal
    closes reduce-only first and opens only once flat; the source avg-entry percent stop now
    latches reduce-only until flat; a net position without a strategy record is closed.
    """

    def __init__(self, config: RsiMacdVolumeMaSwingFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        if config.slippage_pct >= config.stop_loss_pct:
            raise ValueError("slippage_pct must be below stop_loss_pct so the stop stays a loss exit")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_period))
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._last_trade_weekday: int | None = None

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
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        weekday = datetime.fromtimestamp(bar.ts_event / 1e9, tz=timezone.utc).weekday()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        if self._exit_pending or (in_position and not self._has_position_record()):
            # A net position without a strategy position record has no stop basis: exit it.
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig, exit_long, exit_short, stop_long, stop_short = signals

        if long_sig or short_sig:
            self._last_trade_weekday = weekday
        can_exit = self._last_trade_weekday is None or weekday != self._last_trade_weekday

        if can_exit and not self._has_pending():
            if (is_long and stop_long) or (is_short and stop_short):
                self._latch_exit(True)
                return
            if is_long and exit_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            elif is_short and exit_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False

        if self._has_pending():
            return
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _has_position_record(self) -> bool:
        return bool(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_ma = self._prev_ma
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal

        self._ma.update_raw(close)
        self._rsi.update(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._volume_ma.update_raw(volume)

        if not all(
            [
                self._ma.initialized,
                self._rsi.initialized,
                self._macd_fast.initialized,
                self._macd_slow.initialized,
                self._volume_ma.initialized,
            ]
        ):
            self._store_prev(close)
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._store_prev(close, macd_line=macd_line)
            return None

        ma_val = float(self._ma.value)
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value)
        vol_threshold = float(self._volume_ma.value) * (
            1.0 + float(self.config.volume_threshold_pct) / 100.0
        )
        volume_check = volume > vol_threshold

        long_sig = short_sig = False
        exit_long = exit_short = stop_long = stop_short = False
        if trade and prev_close is not None and prev_ma is not None:
            long_ma_cross = _crossed_over(prev_close, prev_ma, close, ma_val)
            short_ma_cross = _crossed_under(prev_close, prev_ma, close, ma_val)
            long_macd_cross = (
                prev_macd is not None
                and prev_signal is not None
                and _crossed_over(prev_macd, prev_signal, macd_line, signal_line)
            )
            short_macd_cross = (
                prev_macd is not None
                and prev_signal is not None
                and _crossed_under(prev_macd, prev_signal, macd_line, signal_line)
            )
            long_sig = volume_check and rsi_val < float(self.config.rsi_overbought) and (
                (long_ma_cross and macd_line > signal_line)
                or (long_macd_cross and close > ma_val)
            )
            short_sig = volume_check and rsi_val > float(self.config.rsi_oversold) and (
                (short_ma_cross and macd_line < signal_line)
                or (short_macd_cross and close < ma_val)
            )
            exit_long = short_ma_cross or rsi_val > float(self.config.rsi_overbought)
            exit_short = long_ma_cross or rsi_val < float(self.config.rsi_oversold)

        stop_long = stop_short = False
        if trade:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                entry = float(positions[0].avg_px_open)
                slip = float(self.config.slippage_pct) / 100.0
                stop_frac = float(self.config.stop_loss_pct) / 100.0
                if self.portfolio.is_net_long(self.config.instrument_id):
                    stop = entry * (1.0 - stop_frac) * (1.0 + slip)
                    stop_long = close < stop
                else:
                    stop = entry * (1.0 + stop_frac) * (1.0 - slip)
                    stop_short = close > stop

        self._store_prev(close, ma_val=ma_val, macd_line=macd_line, signal_line=signal_line)
        if not trade:
            return None
        return long_sig, short_sig, exit_long, exit_short, stop_long, stop_short

    def _store_prev(
        self,
        close: float,
        *,
        ma_val: float | None = None,
        macd_line: float | None = None,
        signal_line: float | None = None,
    ) -> None:
        self._prev_close = close
        if ma_val is not None:
            self._prev_ma = ma_val
        if macd_line is not None:
            self._prev_macd = macd_line
        if signal_line is not None:
            self._prev_signal = signal_line

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        self._exit_pending = False
        self._deferred_entry = None
        self._prev_close = None
        self._prev_ma = None
        self._prev_macd = None
        self._prev_signal = None
        self._last_trade_weekday = None
