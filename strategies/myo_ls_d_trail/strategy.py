from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


STRATEGY_SLUG = "myo-ls-d-trail"


class MyoLsDTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    sl_length_long: PositiveInt = 100
    sl_length_short: PositiveInt = 100
    trail_sma1_long: PositiveInt = 10
    trail_sma2_long: PositiveInt = 20
    trail_sma1_short: PositiveInt = 5
    trail_sma2_short: PositiveInt = 10
    trend_sma_long: PositiveInt = 400
    trend_sma_short: PositiveInt = 300
    short_avg_len: PositiveInt = 20
    mid_avg_len: PositiveInt = 60
    long_avg_len: PositiveInt = 120
    donchian_long: PositiveInt = 8
    donchian_short: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MyoLsDTrail(Strategy):
    """Myo LS_D dual-side score entries with SMA trail exits.

    FMZ index 3282 — Myo_LS_D-Quantitative-Strategy.md. Executable Pine on ``period: 4h``
    with daily Donchian trend via ``request.security``. Long when score>=4 with uptrend;
    short when score>=5. Exits on dual SMA crossunder/over, widened stop bands, or
    opposite signal with baseline filter. ``math.rphi`` golden-ratio targets are
    computed but not wired to ``strategy.close`` in source.

    2026-08-14: ``rrr_S`` uses Pine left-to-right +/- precedence (not grouped division).
    ``isDowntrend`` uses 4h ``donchian(26)``; daily series remains for ``baseLine_D`` only.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. An entry while a
    position is open (flip, or same-bar re-entry after a close) first closes
    reduce-only and opens from ``on_position_closed`` once flat with no pending
    orders; it never nets an opening order against a live position. The source
    stop bands trail rolling lows/highs, so an added ``stop_loss_pct`` stop from the
    actual average fill cancels open orders and latches reduce-only closing until
    flat (no entry on that path).
    """

    def __init__(self, config: MyoLsDTrailConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._trend_sma_long = SimpleMovingAverage(int(config.trend_sma_long))
        self._trend_sma_short = SimpleMovingAverage(int(config.trend_sma_short))
        self._sma1_l = SimpleMovingAverage(int(config.trail_sma1_long))
        self._sma2_l = SimpleMovingAverage(int(config.trail_sma2_long))
        self._sma1_s = SimpleMovingAverage(int(config.trail_sma1_short))
        self._sma2_s = SimpleMovingAverage(int(config.trail_sma2_short))
        self._lows200: deque[float] = deque(maxlen=200)
        self._highs200: deque[float] = deque(maxlen=200)
        self._lows800: deque[float] = deque(maxlen=800)
        self._highs800: deque[float] = deque(maxlen=800)
        self._lows_sl_l: deque[float] = deque(maxlen=int(config.sl_length_long) + 1)
        self._highs_sl_s: deque[float] = deque(maxlen=int(config.sl_length_short) + 1)
        self._closes: deque[float] = deque(maxlen=int(config.long_avg_len) + int(config.short_avg_len) + 1)
        self._daily_highs: deque[float] = deque(maxlen=int(config.donchian_long))
        self._daily_lows: deque[float] = deque(maxlen=int(config.donchian_long))
        self._signal_highs: deque[float] = deque(maxlen=int(config.donchian_short))
        self._signal_lows: deque[float] = deque(maxlen=int(config.donchian_short))
        self._base_line_d = 0.0
        self._prev_close_sma1_l: float | None = None
        self._prev_sma1_l: float | None = None
        self._prev_sma2_l: float | None = None
        self._prev_sma1_s: float | None = None
        self._prev_sma2_s: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._update_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._update_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._update_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        close = bar.close.as_double()
        state = self._update_signal(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position
            and self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        ):
            self._latch_exit(in_position)
            return
        if state is None or self._has_pending():
            return

        closing = False
        if is_long and state["close_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        elif is_short and state["close_short"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        if not is_long and state["long_open"]:
            self._open_or_defer(OrderSide.BUY, close, in_position, closing)
        elif not is_short and state["short_open"]:
            self._open_or_defer(OrderSide.SELL, close, in_position, closing)

    def _open_or_defer(
        self, side: OrderSide, price: float, in_position: bool, closing: bool,
    ) -> None:
        if in_position:
            # Close the live position first; open only once actually flat.
            self._deferred_entry = (side, price)
            if not closing:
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

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_daily(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._daily_highs.append(high)
        self._daily_lows.append(low)
        if len(self._daily_highs) >= int(self.config.donchian_long):
            self._base_line_d = (
                min(self._daily_lows) + max(self._daily_highs)
            ) / 2.0

    def _update_signal(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._lows200.append(low)
        self._highs200.append(high)
        self._lows800.append(low)
        self._highs800.append(high)
        self._lows_sl_l.append(low)
        self._highs_sl_s.append(high)
        self._closes.append(close)
        self._signal_highs.append(high)
        self._signal_lows.append(low)
        self._trend_sma_long.update_raw(close)
        self._trend_sma_short.update_raw(close)
        self._sma1_l.update_raw(close)
        self._sma2_l.update_raw(close)
        self._sma1_s.update_raw(close)
        self._sma2_s.update_raw(close)

        if (
            len(self._lows200) < 200
            or len(self._lows800) < 800
            or not self._trend_sma_long.initialized
            or len(self._closes) < int(self.config.mid_avg_len) + int(self.config.short_avg_len)
        ):
            return None

        lowest_price = min(self._lows200)
        highest_price = max(self._highs200)
        min_800 = min(self._lows800)
        max_800 = max(self._highs800)
        rphi = (math.sqrt(5.0) - 1.0) / 2.0
        tp_target_l = min_800 + (max_800 - min_800) * rphi
        sl_l = lowest_price * 0.995
        rrr_l = tp_target_l - sl_l / sl_l
        lo800 = min(self._lows800)
        hi800 = max(self._highs800)
        hi200 = max(self._highs200)
        lo200 = min(self._lows200)
        rrr_s = lo800 + hi800 - lo800 * rphi / hi200 + 0.005 * hi200 - lo200 - 0.005 * lo200

        closes = list(self._closes)
        short_len = int(self.config.short_avg_len)
        mid_len = int(self.config.mid_avg_len)
        short_avg = sum(closes[-short_len:]) / short_len
        mid_avg = sum(closes[-mid_len:]) / mid_len
        short_avg_lag = sum(closes[-short_len - short_len : -short_len]) / short_len
        mid_avg_lag = sum(closes[-mid_len - mid_len : -mid_len]) / mid_len

        is_uptrend = close > self._base_line_d if self._base_line_d > 0.0 else False
        donchian_short = int(self.config.donchian_short)
        base_short = (
            (min(self._signal_lows) + max(self._signal_highs)) / 2.0
            if len(self._signal_lows) >= donchian_short
            else 0.0
        )
        is_downtrend = close < base_short if base_short > 0.0 else False

        con_a = 1 if low > lowest_price else 0
        con_b = 1 if high > highest_price else 0
        con_c = 1 if close > float(self._trend_sma_long.value) else 0
        con_d = 1 if is_uptrend else 0
        con_e = 1 if rrr_l > 3.0 else 0
        con_a1 = 1 if close > short_avg_lag else 0
        con_b1 = 1 if close > mid_avg_lag else 0
        long_open = con_a + con_b + con_c + con_e + con_a1 + con_b1 >= 4 and con_d >= 1

        con_1 = 1 if high < highest_price else 0
        con_2 = 1 if low < lowest_price else 0
        con_3 = 1 if close < float(self._trend_sma_short.value) else 0
        con_4 = 1 if is_downtrend else 0
        con_5 = 1 if rrr_s > 3.0 else 0
        con_11 = 1 if close < short_avg_lag else 0
        con_12 = 1 if close < mid_avg_lag else 0
        short_open = con_1 + con_2 + con_3 + con_4 + con_5 + con_11 + con_12 >= 5

        prev_close = self._prev_close_sma1_l
        sma1_l = float(self._sma1_l.value)
        sma2_l = float(self._sma2_l.value)
        sma1_s = float(self._sma1_s.value)
        sma2_s = float(self._sma2_s.value)
        prev_sma1_l = self._prev_sma1_l if self._prev_sma1_l is not None else sma1_l
        prev_sma2_l = self._prev_sma2_l if self._prev_sma2_l is not None else sma2_l
        prev_sma1_s = self._prev_sma1_s if self._prev_sma1_s is not None else sma1_s
        prev_sma2_s = self._prev_sma2_s if self._prev_sma2_s is not None else sma2_s
        con_f = 0
        con_6 = 0
        if prev_close is not None:
            con_f = int(
                crossed_under(prev_close, prev_sma1_l, close, sma1_l)
                and crossed_under(prev_close, prev_sma2_l, close, sma2_l)
            )
            con_6 = int(
                crossed_over(prev_close, prev_sma1_s, close, sma1_s)
                and crossed_over(prev_close, prev_sma2_s, close, sma2_s)
            )
        self._prev_close_sma1_l = close
        self._prev_sma1_l = sma1_l
        self._prev_sma2_l = sma2_l
        self._prev_sma1_s = sma1_s
        self._prev_sma2_s = sma2_s

        sl_low = min(list(self._lows_sl_l)[:-1]) if len(self._lows_sl_l) > 1 else low
        sl_high = max(list(self._highs_sl_s)[:-1]) if len(self._highs_sl_s) > 1 else high
        con_g = 1 if close < sl_low * 0.995 else 0
        con_7 = 1 if close > sl_high * 1.005 else 0

        close_long = (con_f > 0 or con_g > 0 or short_open) and close <= self._base_line_d
        close_short = (con_6 > 0 or con_7 > 0 or long_open) and close >= self._base_line_d

        return {
            "long_open": long_open,
            "short_open": short_open,
            "close_long": close_long,
            "close_short": close_short,
        }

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
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._lows200.clear()
        self._highs200.clear()
        self._lows800.clear()
        self._highs800.clear()
        self._lows_sl_l.clear()
        self._highs_sl_s.clear()
        self._closes.clear()
        self._daily_highs.clear()
        self._daily_lows.clear()
        self._signal_highs.clear()
        self._signal_lows.clear()
        self._base_line_d = 0.0
        self._prev_close_sma1_l = None
        self._prev_sma1_l = None
        self._prev_sma2_l = None
        self._prev_sma1_s = None
        self._prev_sma2_s = None
