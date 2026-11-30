from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Ema:
    """Pine ``ta.ema``: SMA-seeded exponential moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = (self.value * (self._period - 1) + value) / self._period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Sdi:
    """Pine ``dirmov``: RMA DI then EMA-smoothed plus/minus."""

    def __init__(self, di_length: int, di_smooth: int) -> None:
        self._tr = _Rma(di_length)
        self._plus_dm = _Rma(di_length)
        self._minus_dm = _Rma(di_length)
        self._plus_ema = _Ema(di_smooth)
        self._minus_ema = _Ema(di_smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None or self._prev_low is None or self._prev_close is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        tr_r = self._tr.update(tr)
        plus_r = self._plus_dm.update(plus_dm)
        minus_r = self._minus_dm.update(minus_dm)
        if tr_r is None or plus_r is None or minus_r is None or tr_r == 0.0:
            return
        plus_raw = 100.0 * plus_r / tr_r
        minus_raw = 100.0 * minus_r / tr_r
        self.plus_di = self._plus_ema.update(plus_raw)
        self.minus_di = self._minus_ema.update(minus_raw)

    @property
    def initialized(self) -> bool:
        return self.plus_di is not None and self.minus_di is not None

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._plus_ema.reset()
        self._minus_ema.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = None
        self.minus_di = None


STRATEGY_SLUG = "sema-sdi-pct-trail-flip"


class SemaSdiPctTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_ema: bool = True
    use_sdi: bool = True
    use_smooth: bool = True
    ema_fast_length: PositiveInt = 58
    ema_slow_length: PositiveInt = 70
    smooth_length: PositiveInt = 3
    di_length: PositiveInt = 1
    di_smooth: PositiveInt = 6
    enable_take_profit: bool = False
    enable_stop_loss: bool = True
    enable_trailing: bool = True
    take_profit_pct: float = 25.0
    stop_loss_pct: float = 4.8
    trail_pct: float = 1.9
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SemaSdiPctTrailFlip(Strategy):
    """Smoothed EMA + SDI sticky stance with percent SL and trailing exit.

    FMZ index 4606 (技术指标策略-风险管理策略-自适应趋势跟踪策略Technical-Indicator-Strategy-Risk-Management-Strategy-Adaptive-Trend-Following-Strategy.md).
    Long when plusDI > minusDI and smoothed fast EMA > smoothed slow EMA; short mirrored.
    Default Pine: TP off, SL 4.8%, trail 1.9% (exit at close once MFE% and giveback both
    reach ``trail_pct``). Date-window inputs are unused (``times = true``). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing Pine
    50% equity x leverage sizing). An opposite signal closes reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders. ``enable_stop_loss`` must stay true (the percent stop is the loss exit); any
    stop, take-profit or trailing exit cancels open orders and latches reduce-only closes
    until flat with nothing pending. After a restart the entry reference is rebuilt from
    the actual average entry price, or the position is closed when there is no strategy
    position record.
    """

    def __init__(self, config: SemaSdiPctTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not config.enable_stop_loss:
            raise ValueError("enable_stop_loss must be true (the percent stop is the loss exit)")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.trail_pct <= 0.0 or config.take_profit_pct <= 0.0:
            raise ValueError("trail_pct and take_profit_pct must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = _Ema(int(config.ema_fast_length))
        self._ema_slow = _Ema(int(config.ema_slow_length))
        self._sema_fast = _Ema(int(config.smooth_length))
        self._sema_slow = _Ema(int(config.smooth_length))
        self._sdi = _Sdi(int(config.di_length), int(config.di_smooth))
        self._entry_price: float | None = None
        self._max_pft = 0.0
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
        long_cond, short_cond = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif in_position and self._entry_price is None and not self._rebuild_entry():
            self._latch_exit(True)
            return
        if not self._has_pending():
            if long_cond:
                if is_short:
                    self._flip(OrderSide.BUY, close)
                    return
                if not is_long:
                    self._open(OrderSide.BUY, close)
                    is_long = True
            if short_cond:
                if is_long and not long_cond:
                    self._flip(OrderSide.SELL, close)
                    return
                if not is_short and not is_long:
                    self._open(OrderSide.SELL, close)
                    is_short = True
        if self._entry_price is None:
            return
        if is_long:
            self._manage_long(high=high, low=low, close=close)
        elif is_short:
            self._manage_short(high=high, low=low, close=close)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)
        self._entry_price = price
        self._max_pft = 0.0

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_trade()
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _rebuild_entry(self) -> bool:
        """Restart recovery: rebuild the stop/trail reference from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._entry_price = float(positions[0].avg_px_open)
        self._max_pft = 0.0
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

    def _exit(self) -> None:
        self._clear_trade()
        self._latch_exit(True)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        emaf = self._ema_fast.update(close)
        emas = self._ema_slow.update(close)
        semaf = self._sema_fast.update(emaf) if emaf is not None else None
        semas = self._sema_slow.update(emas) if emas is not None else None
        self._sdi.update(high, low, close)
        if not trade:
            return False, False
        if emaf is None or emas is None:
            return False, False
        fast = semaf if self.config.use_smooth else emaf
        slow = semas if self.config.use_smooth else emas
        if self.config.use_smooth and (fast is None or slow is None):
            return False, False
        plus = self._sdi.plus_di
        minus = self._sdi.minus_di
        sdi_ok_long = True
        sdi_ok_short = True
        if self.config.use_sdi:
            if plus is None or minus is None:
                return False, False
            sdi_ok_long = plus > minus
            sdi_ok_short = plus < minus
        ema_ok_long = True
        ema_ok_short = True
        if self.config.use_ema:
            ema_ok_long = fast > slow
            ema_ok_short = fast < slow
        return sdi_ok_long and ema_ok_long, sdi_ok_short and ema_ok_short

    def _manage_long(self, *, high: float, low: float, close: float) -> None:
        entry = self._entry_price
        if entry is None or entry <= 0.0:
            return
        pft_pct = (high - entry) / entry * 100.0
        if close > entry:
            self._max_pft = max(pft_pct, self._max_pft)
        sl_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        tr_pct = float(self.config.trail_pct)
        take_profit = entry * (1.0 + tp_pct / 100.0)
        # Scaled comparison avoids float boundary misses at the exact stop level.
        if self.config.enable_stop_loss and low * 100.0 <= entry * (100.0 - sl_pct):
            self._exit()
            return
        if self.config.enable_take_profit and high >= take_profit:
            self._exit()
            return
        if self.config.enable_trailing and pft_pct >= tr_pct and self._max_pft - pft_pct >= tr_pct:
            self._exit()

    def _manage_short(self, *, high: float, low: float, close: float) -> None:
        entry = self._entry_price
        if entry is None or entry <= 0.0:
            return
        pft_pct = (entry - low) / entry * 100.0
        if close < entry:
            self._max_pft = max(pft_pct, self._max_pft)
        sl_pct = float(self.config.stop_loss_pct)
        tp_pct = float(self.config.take_profit_pct)
        tr_pct = float(self.config.trail_pct)
        take_profit = entry * (1.0 - tp_pct / 100.0)
        # Scaled comparison avoids float boundary misses at the exact stop level.
        if self.config.enable_stop_loss and high * 100.0 >= entry * (100.0 + sl_pct):
            self._exit()
            return
        if self.config.enable_take_profit and low <= take_profit:
            self._exit()
            return
        if self.config.enable_trailing and pft_pct >= tr_pct and self._max_pft - pft_pct >= tr_pct:
            self._exit()

    def _clear_trade(self) -> None:
        self._entry_price = None
        self._max_pft = 0.0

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sema_fast.reset()
        self._sema_slow.reset()
        self._sdi.reset()
        self._clear_trade()
        self._exit_pending = False
        self._deferred_entry = None
