from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _SmaDeque:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


STRATEGY_SLUG = "donchian-ema-rsi-atr-breakout-flip"


class DonchianEmaRsiAtrBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    entry_length: PositiveInt = 20
    exit_length: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    volatility_sma_length: PositiveInt = 20
    volume_sma_length: PositiveInt = 20
    use_longs: bool = True
    use_shorts: bool = True
    use_volatility_filter: bool = True
    use_volume_filter: bool = False
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DonchianEmaRsiAtrBreakoutFlip(Strategy):
    """Donchian breakout with EMA, RSI, ATR stop and channel exits.

    FMZ index 3994 (Multi-Indicator-Trend-Breakout-Strategy-with-Dynamic-Stop-Loss.md).
    Long when ``close > highest(high, entryLen)[1]`` with EMA/RSI/vol filters; short mirror.
    Exit on ``lowest(low, exitLen)[1]`` channel break or ATR stop set at entry.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry signal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders; it never opens while the old side is live. The
    existing ATR stop is the loss exit: when a completed bar breaches it, open orders are
    cancelled and the position is closed reduce-only through a latch that holds (no new
    entries) until actually flat with nothing pending. After a restart a missing ATR stop
    is rebuilt from the position's ``avg_px_open``; without a strategy position record,
    average price or ready ATR the position is latch-closed.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip and
    ATR-stop exit latch.
    """

    def __init__(self, config: DonchianEmaRsiAtrBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        entry_len = int(config.entry_length)
        exit_len = int(config.exit_length)
        self._entry_highs: deque[float] = deque(maxlen=entry_len)
        self._entry_lows: deque[float] = deque(maxlen=entry_len)
        self._exit_lows: deque[float] = deque(maxlen=exit_len)
        self._exit_highs: deque[float] = deque(maxlen=exit_len)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_sma = _SmaDeque(int(config.volatility_sma_length))
        self._vol_sma = _SmaDeque(int(config.volume_sma_length))
        self._prev_entry_high: float | None = None
        self._prev_entry_low: float | None = None
        self._prev_exit_low: float | None = None
        self._prev_exit_high: float | None = None
        self._atr_stop: float | None = None
        self._side: int = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float | None] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._atr_stop is None:
            self._restore_stop(is_long)

        stop_hit = self._atr_stop is not None and (
            (is_long and low <= self._atr_stop) or (is_short and high >= self._atr_stop)
        )
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._atr_stop = None
                self._side = 0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        long_sig, short_sig, long_exit, short_exit = signals

        closing = False
        if is_long and long_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            self._atr_stop = None
            self._side = 0
            is_long = False
            closing = True
        elif is_short and short_exit:
            self.close_all_positions(trade_id, reduce_only=True)
            self._atr_stop = None
            self._side = 0
            is_short = False
            closing = True

        atr = self._atr.value
        multiplier = float(self.config.atr_multiplier)
        if long_sig and self.config.use_longs:
            side = OrderSide.BUY
            stop = close - multiplier * atr if atr is not None else None
        elif short_sig and self.config.use_shorts:
            side = OrderSide.SELL
            stop = close + multiplier * atr if atr is not None else None
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            # Source behaviour: a repeated same-side signal re-anchors the ATR stop.
            self._arm(side, stop)
            return
        if is_long or is_short or closing:
            # Close the opposite position first; open only once actually flat.
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._deferred_entry = (side, close, stop)
            return
        if self._has_pending():
            return
        self._arm(side, stop)
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._arm(side, stop)
        self._enter(side, price)

    def _arm(self, side: OrderSide, stop: float | None) -> None:
        if stop is not None:
            self._atr_stop = stop
        self._side = 1 if side == OrderSide.BUY else -1

    def _restore_stop(self, is_long: bool) -> None:
        """Rebuild an ATR stop lost on restart from the cached average entry price.

        Uses ``avg_px_open -/+ atr_multiplier x ATR`` (entry maths, current ATR). Without
        this strategy's position record, a usable average price or a ready ATR the exit
        latch is armed instead, so the position is closed reduce-only with no entry.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        atr = self._atr.value
        if avg <= 0.0 or atr is None or atr <= 0.0:
            self._exit_pending = True
            self._side = 0
            return
        offset = float(self.config.atr_multiplier) * atr
        self._arm(OrderSide.BUY if is_long else OrderSide.SELL,
                  avg - offset if is_long else avg + offset)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        entry_high = (
            max(self._entry_highs) if len(self._entry_highs) >= int(self.config.entry_length) else None
        )
        entry_low = (
            min(self._entry_lows) if len(self._entry_lows) >= int(self.config.entry_length) else None
        )
        exit_low = (
            min(self._exit_lows) if len(self._exit_lows) >= int(self.config.exit_length) else None
        )
        exit_high = (
            max(self._exit_highs) if len(self._exit_highs) >= int(self.config.exit_length) else None
        )

        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        atr_val = self._atr.update(high, low, close)
        atr_sma_val = self._atr_sma.update(atr_val) if atr_val is not None else None
        vol_sma_val = self._vol_sma.update(volume)

        long_sig = short_sig = long_exit = short_exit = False
        if (
            trade
            and self._ema.initialized
            and self._rsi.initialized
            and atr_val is not None
            and self._prev_entry_high is not None
            and self._prev_entry_low is not None
            and self._prev_exit_low is not None
            and self._prev_exit_high is not None
        ):
            volatility_pass = (
                not self.config.use_volatility_filter
                or (atr_sma_val is not None and atr_val > atr_sma_val)
            )
            volume_pass = (
                not self.config.use_volume_filter
                or (vol_sma_val is not None and volume > vol_sma_val)
            )
            long_sig = (
                close > self._prev_entry_high
                and close > float(self._ema.value)
                and float(self._rsi.value) > 50.0
                and volatility_pass
                and volume_pass
            )
            short_sig = (
                close < self._prev_entry_low
                and close < float(self._ema.value)
                and float(self._rsi.value) < 50.0
                and volatility_pass
                and volume_pass
            )
            long_exit = close < self._prev_exit_low
            short_exit = close > self._prev_exit_high

        self._entry_highs.append(high)
        self._entry_lows.append(low)
        self._exit_lows.append(low)
        self._exit_highs.append(high)
        self._prev_entry_high = entry_high
        self._prev_entry_low = entry_low
        self._prev_exit_low = exit_low
        self._prev_exit_high = exit_high

        if not self._ema.initialized or not self._rsi.initialized or atr_val is None:
            return None
        return long_sig, short_sig, long_exit, short_exit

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
        self._entry_highs.clear()
        self._entry_lows.clear()
        self._exit_lows.clear()
        self._exit_highs.clear()
        self._ema.reset()
        self._rsi.reset()
        self._prev_entry_high = None
        self._prev_entry_low = None
        self._prev_exit_low = None
        self._prev_exit_high = None
        self._atr_stop = None
        self._side = 0
