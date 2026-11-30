from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "supertrend-qqe-ema-trend-long"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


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


class _PineV4SuperTrend:
    def __init__(self, atr_period: int, multiplier: float) -> None:
        self._atr = _WilderAtr(atr_period)
        self._multiplier = multiplier
        self._up: float | None = None
        self._dn: float | None = None
        self._closes: deque[float] = deque(maxlen=3)
        self.trend = 1
        self.initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        src = (high + low) / 2.0
        atr_val = self._atr.update(high, low, close)
        self._closes.append(close)
        if atr_val is None:
            return
        up = src - self._multiplier * atr_val
        dn = src + self._multiplier * atr_val
        if self._up is not None and self._dn is not None and len(self._closes) >= 3:
            close_2 = self._closes[-3]
            prev_up = self._up
            prev_dn = self._dn
            up = max(up, prev_up) if close_2 > prev_up else up
            dn = min(dn, prev_dn) if close_2 < prev_dn else dn
            if self.trend == -1 and close_2 > prev_dn:
                self.trend = 1
            elif self.trend == 1 and close_2 < prev_up:
                self.trend = -1
            self.initialized = True
        self._up = up
        self._dn = dn


class _QqeMod:
    def __init__(self, rsi_len: int, smooth: int, fast_factor: int, basis_len: int = 50) -> None:
        self._rsi = _WilderRsi(rsi_len)
        self._smooth = smooth
        self._wilders = rsi_len * 2 - 1
        self._fast_factor = fast_factor
        self._basis_len = basis_len
        self._rsi_ma: float | None = None
        self._prev_rsi_ma: float | None = None
        self._atr_rsi_ma: float | None = None
        self._ma_atr_rsi: float | None = None
        self._dar: float | None = None
        self._centered: deque[float] = deque(maxlen=basis_len)
        self.condition: bool | None = None
        self.initialized = False

    def update(self, close: float) -> None:
        self._rsi.update(close)
        if not self._rsi.initialized:
            return
        rsi_val = self._rsi.value
        self._prev_rsi_ma = self._rsi_ma
        self._rsi_ma = _ema_next(self._rsi_ma, rsi_val, self._smooth)
        if self._prev_rsi_ma is None:
            return
        atr_rsi = abs(self._prev_rsi_ma - self._rsi_ma)
        self._ma_atr_rsi = _ema_next(self._ma_atr_rsi, atr_rsi, self._wilders)
        if self._ma_atr_rsi is None:
            return
        self._dar = _ema_next(self._dar, self._ma_atr_rsi, self._wilders)
        if self._dar is None:
            return
        centered = self._prev_rsi_ma - 50.0
        self._centered.append(centered)
        if len(self._centered) < self._basis_len:
            return
        values = list(self._centered)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        upper = basis + 0.35 * deviation
        lower = basis - 0.35 * deviation
        if centered > upper:
            self.condition = True
        elif centered < lower:
            self.condition = False
        else:
            self.condition = None
        self.initialized = True


class SupertrendQqeEmaTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    st_atr_period: PositiveInt = 9
    st_atr_multiplier: PositiveFloat = 3.9
    qqe_rsi_length: PositiveInt = 6
    qqe_rsi_smoothing: PositiveInt = 5
    qqe_fast_factor: PositiveInt = 3
    trend_ema_period: PositiveInt = 52
    only_long: bool = True
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendQqeEmaTrendLong(Strategy):
    """SuperTrend plus QQE MOD and open/close EMA trend filter (long-only default).

    FMZ index 4296 (多重指标量化交易策略Comprehensive-Quantitative-Trading-Strategy-Based-on-Multiple-Indicators.md).
    Long when SuperTrend uptrend, QQE bullish band and close EMA above open EMA; close when
    condition fails. Pine ``OnlyLong=true`` default. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Short branch omitted while ``only_long`` is true.

    2026-08-19 review: QQE condition is non-sticky; between-band bars are ``na`` in Pine.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). With
    ``only_long`` disabled, an opposite signal closes reduce-only first and defers the new
    entry until ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar's low (high for shorts) breaches the percentage from the actual average entry price
    (rebuilt from the cache after a restart), then latches (cancel open orders, keep closing)
    until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SupertrendQqeEmaTrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self._supertrend = _PineV4SuperTrend(
            int(config.st_atr_period),
            float(config.st_atr_multiplier),
        )
        self._qqe = _QqeMod(
            int(config.qqe_rsi_length),
            int(config.qqe_rsi_smoothing),
            int(config.qqe_fast_factor),
        )
        self._open_ema = ExponentialMovingAverage(int(config.trend_ema_period))
        self._close_ema = ExponentialMovingAverage(int(config.trend_ema_period))
        self._prev_close_ema: float | None = None
        self._prev_open_ema: float | None = None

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
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if self.config.only_long:
            if long_sig and not is_long:
                self._enter(OrderSide.BUY, close)
            elif not long_sig and is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if long_sig and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)
        elif not long_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif not short_sig and is_short:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._supertrend.update(high, low, close)
        self._qqe.update(close)
        self._open_ema.update_raw(open_)
        self._close_ema.update_raw(close)
        if not (
            self._supertrend.initialized
            and self._qqe.initialized
            and self._open_ema.initialized
            and self._close_ema.initialized
        ):
            return None
        prev_close_ema = self._prev_close_ema
        prev_open_ema = self._prev_open_ema
        close_ema = float(self._close_ema.value)
        open_ema = float(self._open_ema.value)
        trend_av2 = False
        if prev_close_ema is not None and prev_open_ema is not None:
            trend_av2 = prev_close_ema >= prev_open_ema
        qqe_ok = self._qqe.condition is True
        long_sig = self._supertrend.trend == 1 and qqe_ok and trend_av2
        short_sig = (
            self._supertrend.trend == -1
            and self._qqe.condition is False
            and not trend_av2
        )
        self._prev_close_ema = close_ema
        self._prev_open_ema = open_ema
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        entry = self._position_avg()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._prev_close_ema = None
        self._prev_open_ema = None
