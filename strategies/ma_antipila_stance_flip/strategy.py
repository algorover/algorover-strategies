from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-antipila-stance-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _MaEngine:
    """Selectable MA types 1–7 from Pine (default SMA)."""

    def __init__(self, *, length: int, ma_type: int) -> None:
        self._length = length
        self._ma_type = ma_type
        self._sma = SimpleMovingAverage(length) if ma_type in (1, 7) else None
        self._ema = ExponentialMovingAverage(length) if ma_type in (2, 3, 4, 5, 6) else None
        self._vwma_src_vol: deque[float] = deque(maxlen=length)
        self._vwma_vol: deque[float] = deque(maxlen=length)
        self._ema1: float | None = None
        self._ema2: float | None = None
        self._ema3: float | None = None
        self._close_ema1: float | None = None
        self._close_ema2: float | None = None
        self._kama: float | None = None
        self._noise_sum = 0.0
        self._noise_window: deque[float] = deque(maxlen=length)
        self._src_window: deque[float] = deque(maxlen=length + 1)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._ready = False

    def update(self, *, src: float, high: float, low: float, volume: float) -> float | None:
        length = self._length
        ma_type = self._ma_type
        if ma_type == 1:
            assert self._sma is not None
            self._sma.update_raw(src)
            return float(self._sma.value) if self._sma.initialized else None
        if ma_type == 2:
            assert self._ema is not None
            self._ema.update_raw(src)
            return float(self._ema.value) if self._ema.initialized else None
        if ma_type == 3:
            self._vwma_src_vol.append(src * volume)
            self._vwma_vol.append(volume)
            if len(self._vwma_vol) < length:
                return None
            vol_sum = sum(self._vwma_vol)
            if vol_sum <= 0.0:
                return None
            return sum(self._vwma_src_vol) / vol_sum
        if ma_type == 4:
            self._ema1 = _ema_next(self._ema1, src, length)
            self._close_ema1 = _ema_next(self._close_ema1, src, length)
            self._close_ema2 = _ema_next(self._close_ema2, self._close_ema1, length)
            if self._ema1 is None or self._close_ema2 is None:
                return None
            return 2.0 * self._ema1 - self._close_ema2
        if ma_type == 5:
            self._ema1 = _ema_next(self._ema1, src, length)
            self._ema2 = _ema_next(self._ema2, self._ema1 if self._ema1 is not None else src, length)
            self._ema3 = _ema_next(self._ema3, self._ema2 if self._ema2 is not None else src, length)
            if self._ema1 is None or self._ema2 is None or self._ema3 is None:
                return None
            if not self._ready:
                self._ready = True
                return None
            return 3.0 * self._ema1 - 3.0 * self._ema2 + self._ema3
        if ma_type == 6:
            self._src_window.append(src)
            noise = abs(src - self._src_window[-2]) if len(self._src_window) >= 2 else 0.0
            self._noise_window.append(noise)
            self._noise_sum = sum(self._noise_window)
            if len(self._src_window) <= length:
                return None
            signal = abs(src - self._src_window[0])
            nefr = signal / self._noise_sum if self._noise_sum != 0.0 else 0.0
            nsmooth = (nefr * 0.15 + 0.05) ** 2
            prev = self._kama if self._kama is not None else src
            self._kama = prev + nsmooth * (src - prev)
            return self._kama
        # type 7 price channel center
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < length:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        if self._sma is not None:
            self._sma.reset()
        if self._ema is not None:
            self._ema.reset()
        self._vwma_src_vol.clear()
        self._vwma_vol.clear()
        self._ema1 = None
        self._ema2 = None
        self._ema3 = None
        self._close_ema1 = None
        self._close_ema2 = None
        self._kama = None
        self._noise_sum = 0.0
        self._noise_window.clear()
        self._src_window.clear()
        self._highs.clear()
        self._lows.clear()
        self._ready = False


class MaAntipilaStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 30
    ma_type: PositiveInt = 1
    antipila: bool = True
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MaAntipilaStanceFlip(Strategy):
    """Selectable MA with antipila sticky trend and flip entries.

    FMZ index 3554 (Single-Side-Entry-Strategy-Based-on-Moving-Average.md).
    Pine ``trend``: when ``anti`` (default true), ``low > ma → 1``, ``high < ma → -1``,
    else hold ``trend[1]``; when ``anti`` false, close vs ma sets stance. Long on
    ``trend==1 and trend[1]==-1``; short on ``trend==-1 and trend[1]==1``. Default
    ``type=1`` SMA(30). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces Pine equity sizing). An
    opposite flip closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes when a completed bar
    breaches the percentage from the actual average entry price. Exits latch (cancel
    open orders, keep closing reduce-only) until actually flat with nothing pending;
    after a stop the strategy waits for the next trend flip.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MaAntipilaStanceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.ma_type < 1 or config.ma_type > 7:
            raise ValueError("ma_type must be 1..7")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = _MaEngine(length=int(config.ma_length), ma_type=int(config.ma_type))
        self._trend = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and self.config.allow_short and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        ma_val = self._ma.update(src=close, high=high, low=low, volume=volume)
        if ma_val is None:
            return False, False
        prev_trend = self._trend
        if self.config.antipila:
            if low > ma_val:
                trend = 1
            elif high < ma_val:
                trend = -1
            else:
                trend = prev_trend
        elif close > ma_val:
            trend = 1
        elif close < ma_val:
            trend = -1
        else:
            trend = prev_trend
        long_sig = short_sig = False
        if trade:
            long_sig = trend == 1 and prev_trend == -1
            short_sig = trend == -1 and prev_trend == 1
            self._trend = trend
        return long_sig, short_sig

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._ma.reset()
        self._trend = 0
        self._exit_pending = False
        self._deferred_entry = None
