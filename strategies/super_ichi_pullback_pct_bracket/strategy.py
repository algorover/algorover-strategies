from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque(maxlen=period)
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return
        self.value = ((self._period - 1) * self.value + true_range) / self._period

    def reset(self) -> None:
        self._seed.clear()
        self._previous_close = None
        self.value = None


@dataclass
class _LuxLineState:
    upper: float = 0.0
    lower: float = 0.0
    os: int = 0
    max_v: float = 0.0
    min_v: float = 0.0
    prev_src: float | None = None


def _crossed(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return (prev_a <= prev_b and a > b) or (prev_a >= prev_b and a < b)


def _lux_avg(src: float, hl2: float, atr: float, mult: float, state: _LuxLineState) -> float:
    up = hl2 + atr * mult
    dn = hl2 - atr * mult
    if state.prev_src is not None and state.prev_src < state.upper:
        upper = min(up, state.upper)
    else:
        upper = up
    if state.prev_src is not None and state.prev_src > state.lower:
        lower = max(dn, state.lower)
    else:
        lower = dn

    if src > upper:
        os = 1
    elif src < lower:
        os = 0
    else:
        os = state.os
    spt = lower if os == 1 else upper
    prev_src = state.prev_src if state.prev_src is not None else src
    crossed = _crossed(prev_src, spt, src, spt)
    if crossed:
        max_v = max(src, state.max_v)
        min_v = min(src, state.min_v)
    elif os == 1:
        max_v = max(src, state.max_v)
        min_v = spt
    else:
        max_v = spt
        min_v = min(src, state.min_v)

    state.upper = upper
    state.lower = lower
    state.os = os
    state.max_v = max_v
    state.min_v = min_v
    state.prev_src = src
    return (max_v + min_v) / 2.0


@dataclass(frozen=True)
class _SignalSnapshot:
    long_entry: bool
    short_entry: bool
    long_stop: float
    long_tp: float
    short_stop: float
    short_tp: float


class _SuperIchiEngine:
    def __init__(
        self,
        *,
        tenkan_len: int,
        tenkan_mult: float,
        kijun_len: int,
        kijun_mult: float,
        span_b_len: int,
        span_b_mult: float,
        displacement: int,
        pullback_length: int,
        swing_length: int,
        atr_length: int,
        atr_multiplier: int,
        use_atr_override: bool,
        profit_factor: float,
    ) -> None:
        self.cloud_lag = max(1, displacement - 1)
        self.pullback_length = pullback_length
        self.swing_length = swing_length
        self.use_atr_override = use_atr_override
        self.profit_factor = profit_factor
        self._tenkan_state = _LuxLineState()
        self._kijun_state = _LuxLineState()
        self._span_b_state = _LuxLineState()
        self._tenkan_atr = _WilderAtr(tenkan_len)
        self._kijun_atr = _WilderAtr(kijun_len)
        self._span_b_atr = _WilderAtr(span_b_len)
        self._swing_atr = _WilderAtr(atr_length)
        self._tenkan_len = tenkan_len
        self._tenkan_mult = tenkan_mult
        self._kijun_len = kijun_len
        self._kijun_mult = kijun_mult
        self._span_b_len = span_b_len
        self._span_b_mult = span_b_mult
        self._atr_multiplier = atr_multiplier
        self._lows: deque[float] = deque(maxlen=swing_length)
        self._highs: deque[float] = deque(maxlen=swing_length)
        self._senkou_a_history: deque[float] = deque(maxlen=self.cloud_lag + 1)
        self._senkou_b_history: deque[float] = deque(maxlen=self.cloud_lag + 1)
        self._bars_since_long_pullback = 10_000
        self._bars_since_short_pullback = 10_000

    def update(self, *, open_: float, high: float, low: float, close: float) -> _SignalSnapshot | None:
        hl2 = (high + low) / 2.0
        self._tenkan_atr.update(high, low, close)
        self._kijun_atr.update(high, low, close)
        self._span_b_atr.update(high, low, close)
        self._swing_atr.update(high, low, close)
        if (
            self._tenkan_atr.value is None
            or self._kijun_atr.value is None
            or self._span_b_atr.value is None
            or self._swing_atr.value is None
        ):
            return None

        tenkan = _lux_avg(
            close,
            hl2,
            self._tenkan_atr.value,
            self._tenkan_mult,
            self._tenkan_state,
        )
        kijun = _lux_avg(
            close,
            hl2,
            self._kijun_atr.value,
            self._kijun_mult,
            self._kijun_state,
        )
        senkou_b = _lux_avg(
            close,
            hl2,
            self._span_b_atr.value,
            self._span_b_mult,
            self._span_b_state,
        )
        senkou_a = (kijun + tenkan) / 2.0
        self._senkou_a_history.append(senkou_a)
        self._senkou_b_history.append(senkou_b)
        if len(self._senkou_a_history) <= self.cloud_lag:
            return None

        lagged_a = self._senkou_a_history[-1 - self.cloud_lag]
        lagged_b = self._senkou_b_history[-1 - self.cloud_lag]

        if close < kijun and close < tenkan:
            self._bars_since_long_pullback = 0
        else:
            self._bars_since_long_pullback += 1
        if close > kijun and close > tenkan:
            self._bars_since_short_pullback = 0
        else:
            self._bars_since_short_pullback += 1

        self._lows.append(low)
        self._highs.append(high)
        if len(self._lows) < self.swing_length:
            return None

        long_sen = tenkan > kijun and close > tenkan and kijun > lagged_a
        short_sen = tenkan < kijun and close < tenkan and kijun < lagged_a
        long_senkou = lagged_a > lagged_b
        short_senkou = lagged_a < lagged_b
        long_pullback = self._bars_since_long_pullback <= self.pullback_length
        short_pullback = self._bars_since_short_pullback <= self.pullback_length

        atr_override = (
            self._swing_atr.value * float(self._atr_multiplier)
            if self.use_atr_override
            else 0.0
        )
        swing_low = min(self._lows)
        swing_high = max(self._highs)
        long_sl = min(close - atr_override, swing_low)
        short_sl = max(close + atr_override, swing_high)
        long_stop_pct = abs((1.0 - (long_sl / close)) * 100.0) if close > 0 else 0.0
        short_stop_pct = abs((1.0 - (short_sl / close)) * 100.0) if close > 0 else 0.0
        long_tp = close + close * (long_stop_pct * self.profit_factor / 100.0)
        short_tp = close - close * (short_stop_pct * self.profit_factor / 100.0)

        return _SignalSnapshot(
            long_entry=long_sen and long_senkou and long_pullback,
            short_entry=short_sen and short_senkou and short_pullback,
            long_stop=long_sl,
            long_tp=long_tp,
            short_stop=short_sl,
            short_tp=short_tp,
        )


STRATEGY_SLUG = "super-ichi-pullback-pct-bracket"


class SuperIchiPullbackPctBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_len: PositiveInt = 9
    tenkan_mult: PositiveFloat = 2.0
    kijun_len: PositiveInt = 26
    kijun_mult: PositiveFloat = 4.0
    span_b_len: PositiveInt = 52
    span_b_mult: PositiveFloat = 6.0
    displacement: PositiveInt = 26
    pullback_length: PositiveInt = 5
    swing_length: PositiveInt = 15
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveInt = 1
    use_atr_override: bool = True
    profit_factor: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SuperIchiPullbackPctBracket(Strategy):
    """SuperIchi Lux pullback entries with swing-low/high bracket exits.

    FMZ index 5322 (Super-Ichi-Strategy.md). LuxAlgo SuperIchi tenkan/kijun/cloud
    alignment plus recent pullback into the lines; bracket stop from swing high/low
    with optional ATR floor and take-profit at profit_factor × stop distance. Pine
    risk-based qty replaced by a fixed fraction of initial capital (0.3). Source period 1d. Pine
    ``in_date_range`` filter omitted (live runs outside FMZ backtest window).

    Changelog 2026-08-21: review 5322 — bracket exit no longer blocks same-bar
    re-entry when Pine conditions still hold.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). A bracket exit cancels orders and latches
    reduce-only closes until flat with nothing pending; an entry signal on that bar, or an
    opposite entry against an open position, is deferred until ``on_position_closed``
    proves the account flat with nothing pending. A net position without bracket state
    (restart) is closed.
    """

    def __init__(self, config: SuperIchiPullbackPctBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = self._new_engine()
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0

    def _new_engine(self) -> _SuperIchiEngine:
        return _SuperIchiEngine(
            tenkan_len=int(self.config.tenkan_len),
            tenkan_mult=float(self.config.tenkan_mult),
            kijun_len=int(self.config.kijun_len),
            kijun_mult=float(self.config.kijun_mult),
            span_b_len=int(self.config.span_b_len),
            span_b_mult=float(self.config.span_b_mult),
            displacement=int(self.config.displacement),
            pullback_length=int(self.config.pullback_length),
            swing_length=int(self.config.swing_length),
            atr_length=int(self.config.atr_length),
            atr_multiplier=int(self.config.atr_multiplier),
            use_atr_override=self.config.use_atr_override,
            profit_factor=float(self.config.profit_factor),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        elif (is_long and self._long_stop <= 0.0) or (is_short and self._short_stop <= 0.0):
            # Net position without bracket state (e.g. restart): exit rather than hold unprotected.
            self._latch_exit(True)
            return
        if state is None or self._has_pending():
            return

        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()
        exit_hit = False
        if is_long and (low <= self._long_stop or high >= self._long_tp):
            self._long_stop = self._long_tp = 0.0
            exit_hit = True
            is_long = False
        if is_short and (high >= self._short_stop or low <= self._short_tp):
            self._short_stop = self._short_tp = 0.0
            exit_hit = True
            is_short = False

        entry: tuple[OrderSide, float, float, float] | None = None
        if state.long_entry and not is_long:
            entry = (OrderSide.BUY, close, state.long_stop, state.long_tp)
        elif state.short_entry and not is_short:
            entry = (OrderSide.SELL, close, state.short_stop, state.short_tp)

        if in_position and (exit_hit or entry is not None):
            if exit_hit:
                # Latch: keep closing reduce-only on later bars until actually flat.
                self._exit_pending = True
                self.cancel_all_orders(self.config.instrument_id)
            # The (re-)entry opens only once actually flat with nothing pending.
            self._deferred_entry = entry
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry is not None:
            self._open(entry)

    def _open(self, entry: tuple[OrderSide, float, float, float]) -> None:
        side, close, stop, target = entry
        if side == OrderSide.BUY:
            self._long_stop, self._long_tp = stop, target
        else:
            self._short_stop, self._short_tp = stop, target
        self._enter(side, close)

    def _advance(self, bar: Bar) -> _SignalSnapshot | None:
        return self._engine.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if not self._is_flat() or self._has_pending():
            return
        self._exit_pending = False
        self._open(entry)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._engine = self._new_engine()
        self._long_stop = self._long_tp = self._short_stop = self._short_tp = 0.0
        self._exit_pending = False
        self._deferred_entry = None
