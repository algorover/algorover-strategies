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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "fvg-ema-volume-atr-bracket-flip"

class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


class FvgEmaVolumeAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 50
    ema_slow_length: PositiveInt = 200
    volume_ma_length: PositiveInt = 20
    volume_mult: PositiveFloat = 1.5
    body_ma_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 2.0
    stop_loss_atr_mult: PositiveFloat = 1.2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FvgEmaVolumeAtrBracketFlip(Strategy):
    """EMA-trend FVG with volume/body filters and ATR brackets.

    FMZ index 5758 (High-Frequency-Fair-Value-Gap-Momentum-Trading-Strategy-with-EMA-
    and-ATR-Based-Dynamic-Exit.md). Bullish FVG ``low[2] > high`` with EMA50 above
    EMA200, volume > 1.5× SMA(volume), and |close-open| above SMA of body range;
    bearish mirror. Brackets: TP 2×ATR, SL 1.2×ATR. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Review 2026-08-21: volume/body filters now update
    rolling averages with the current bar before compare (Pine ``ta.sma`` semantics).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry (with its brackets) until ``on_position_closed`` proves
    the account flat with no pending orders. A bracket hit (TP or SL) cancels open orders
    and latches reduce-only closing until flat with nothing pending; no entry on that bar.
    After a restart without recorded bracket state, the SL/TP distances are rebuilt from
    the position's ``avg_px_open`` with the current ATR, or the position is closed through
    the latch when ATR is not ready or no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: FvgEmaVolumeAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema50 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema200 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        body_len = int(config.body_ma_length)
        self._body_series: deque[float] = deque(maxlen=body_len)
        self._atr = _WilderAtr(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._opens: deque[float] = deque(maxlen=3)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_set = False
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(high=high, low=low, long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        atr = float(self._atr.value or 0.0)
        sl_dist = atr * float(self.config.stop_loss_atr_mult)
        tp_dist = atr * float(self.config.take_profit_atr_mult)
        if long_sig and not is_long:
            entry = (OrderSide.BUY, close, close - sl_dist, close + tp_dist)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, close, close + sl_dist, close - tp_dist)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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
        self._bracket_set = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _exit_hit(self, *, high: float, low: float, long: bool) -> bool:
        """Bracket check; rebuilds missing bracket state from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if not self._bracket_set:
            entry = float(positions[0].avg_px_open)
            atr = float(self._atr.value or 0.0) if self._atr.initialized else 0.0
            if entry <= 0.0 or atr <= 0.0:
                return True
            sl_dist = atr * float(self.config.stop_loss_atr_mult)
            tp_dist = atr * float(self.config.take_profit_atr_mult)
            if long:
                self._stop_price, self._take_profit_price = entry - sl_dist, entry + tp_dist
            else:
                self._stop_price, self._take_profit_price = entry + sl_dist, entry - tp_dist
            self._bracket_set = True
        return self._bracket_hit(high=high, low=low, long=long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        body = abs(close - open_)

        long_sig = False
        short_sig = False

        fvg_up = False
        fvg_down = False
        if len(self._highs) >= 2 and len(self._lows) >= 2:
            two_back_high = self._highs[-2]
            two_back_low = self._lows[-2]
            fvg_up = two_back_low > high
            fvg_down = two_back_high < low

        self._volume_ma.update_raw(volume)
        self._ema50.update_raw(close)
        self._ema200.update_raw(close)
        self._atr.update(high, low, close)
        self._body_series.append(body)

        vol_ok = (
            self._volume_ma.initialized
            and volume
            > float(self._volume_ma.value) * float(self.config.volume_mult)
        )
        body_ok = (
            len(self._body_series) >= int(self.config.body_ma_length)
            and body > sum(self._body_series) / len(self._body_series)
        )
        trend_bull = (
            self._ema50.initialized
            and self._ema200.initialized
            and float(self._ema50.value) > float(self._ema200.value)
        )
        trend_bear = (
            self._ema50.initialized
            and self._ema200.initialized
            and float(self._ema50.value) < float(self._ema200.value)
        )

        if trade and self._atr.initialized:
            valid_bull = fvg_up and vol_ok and body_ok and trend_bull
            valid_bear = fvg_down and vol_ok and body_ok and trend_bear
            long_sig = valid_bull
            short_sig = valid_bear

        self._highs.append(high)
        self._lows.append(low)
        self._opens.append(open_)
        return long_sig, short_sig

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._bracket_set = True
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
        self._ema50.reset()
        self._ema200.reset()
        self._volume_ma.reset()
        self._body_series.clear()
        self._highs.clear()
        self._lows.clear()
        self._opens.clear()
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_set = False
        self._exit_pending = False
        self._deferred_entry = None
