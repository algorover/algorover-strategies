from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.period:
                return None
            self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value += alpha * (value - self.value)
        return self.value


class _SchaffTrendCycle:
    """Pine v4 STC from FMZ 3982 WOMBO COMBO."""

    def __init__(self, cycle_length: int, fast: int, slow: int, d1: int, d2: int) -> None:
        self._fast = _PineEma(fast)
        self._slow = _PineEma(slow)
        self._cycle = cycle_length
        self._d1 = d1
        self._d2 = d2
        self._macd_window: deque[float] = deque(maxlen=cycle_length)
        self._k_window: deque[float] = deque(maxlen=cycle_length)
        self._d_ema = _PineEma(d1)
        self._stc_ema = _PineEma(d2)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return None
        macd = fast - slow
        self._macd_window.append(macd)
        if len(self._macd_window) < self._cycle:
            return None
        lo = min(self._macd_window)
        hi = max(self._macd_window)
        k = 0.0 if hi == lo else 100.0 * (macd - lo) / (hi - lo)
        d = self._d_ema.update(k)
        if d is None:
            return None
        self._k_window.append(d)
        if len(self._k_window) < self._cycle:
            return None
        lo2 = min(self._k_window)
        hi2 = max(self._k_window)
        kd = 0.0 if hi2 == lo2 else 100.0 * (d - lo2) / (hi2 - lo2)
        stc = self._stc_ema.update(kd)
        if stc is None:
            return None
        self.value = max(0.0, min(100.0, stc))
        return self.value


STRATEGY_SLUG = "stc-inflection-pct-bracket-flip"


class StcInflectionPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 200
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stc_cycle_length: PositiveInt = 10
    stc_fast_length: PositiveInt = 23
    stc_slow_length: PositiveInt = 50
    stc_lower_limit: PositiveFloat = 10.0
    stc_upper_limit: PositiveFloat = 90.0
    stop_loss_pct: PositiveFloat = 0.05
    take_profit_pct: PositiveFloat = 0.10
    use_ema_filter: bool = False
    use_vwap_filter: bool = False
    use_macd_filter: bool = False
    use_bb_filter: bool = False
    use_stc_filter: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StcInflectionPctBracketFlip(Strategy):
    """STC inflection entries with optional EMA/VWAP/MACD/BB filters and percent brackets.

    FMZ index 3982 (Multi-indicator-Strategy-to-Identify-Trading-Inflection-Points-in-Quant-
    Trading.md). Default Pine toggles run STC only: long on STC cross above 10, short on
    cross below 90. Optional EMA200, session VWAP, MACD and BB legs match Pine defaults off.
    Stop 5% and take profit 10%. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The percent brackets are measured from the actual average fill on completed bars
    (restart-safe) instead of the signal close; a hit (or a net position without a
    strategy position record) latches cancel + reduce-only close until flat with
    nothing pending and opens nothing on that bar. A reversal closes reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: StcInflectionPctBracketFlipConfig) -> None:
        super().__init__(config)
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0.001 and 1")
        if not 0.001 <= config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction between 0.001 and 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._bb_closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal_hist: deque[float] = deque(maxlen=9)
        self._stc = _SchaffTrendCycle(
            int(config.stc_cycle_length),
            int(config.stc_fast_length),
            int(config.stc_slow_length),
            3,
            3,
        )
        self._session_pv = 0.0
        self._session_vol = 0.0
        self._vwap = 0.0
        self._prev_stc = 0.0
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._prev_close = 0.0
        self._prev_upper_bb = 0.0
        self._prev_lower_bb = 0.0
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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        signals = self._advance(bar, trade=True)
        if signals is None:
            return None
        long_sig, short_sig = signals
        return {"long": long_sig, "short": short_sig, "exit_long": False, "exit_short": False}

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source stop/take-profit fractions from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct) * 100.0
        tp = float(self.config.take_profit_pct) * 100.0
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl) or high >= entry * (100.0 + tp)
        return high >= entry * (100.0 + sl) or low <= entry * (100.0 - tp)

    def _bb(self, close: float) -> tuple[float, float, float] | None:
        self._bb_closes.append(close)
        if len(self._bb_closes) < self._bb_closes.maxlen:
            return None
        values = list(self._bb_closes)
        basis = sum(values) / len(values)
        dev = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        mult = float(self.config.bb_mult)
        return basis, basis + mult * dev, basis - mult * dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0
        self._session_pv += typical * volume
        self._session_vol += volume
        if self._session_vol > 0.0:
            self._vwap = self._session_pv / self._session_vol
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        stc_val = self._stc.update(close)
        if stc_val is None or not self._ema.initialized:
            self._prev_close = close
            return None
        if not (self._macd_fast.initialized and self._macd_slow.initialized):
            self._prev_close = close
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal_hist.append(macd_line)
        if len(self._macd_signal_hist) < 9:
            self._prev_close = close
            return None
        signal_line = sum(self._macd_signal_hist) / len(self._macd_signal_hist)
        bb = self._bb(close)
        if bb is None:
            self._prev_close = close
            self._prev_stc = stc_val
            return None
        _, upper_bb, lower_bb = bb
        ema_val = float(self._ema.value)

        stc_buy = _crossed_over(self._prev_stc, float(self.config.stc_lower_limit), stc_val, float(self.config.stc_lower_limit))
        stc_sell = _crossed_under(self._prev_stc, float(self.config.stc_upper_limit), stc_val, float(self.config.stc_upper_limit))
        macd_buy = _crossed_under(self._prev_signal, self._prev_macd, signal_line, macd_line) and macd_line < 0.0
        macd_sell = _crossed_under(self._prev_macd, self._prev_signal, macd_line, signal_line) and signal_line > 0.0
        bb_buy = _crossed_under(self._prev_close, self._prev_lower_bb, close, lower_bb)
        bb_sell = _crossed_over(self._prev_close, self._prev_upper_bb, close, upper_bb)

        long_sig = (
            (stc_buy if self.config.use_stc_filter else True)
            and (close > ema_val if self.config.use_ema_filter else True)
            and (close > self._vwap if self.config.use_vwap_filter else True)
            and (macd_buy if self.config.use_macd_filter else True)
            and (bb_buy if self.config.use_bb_filter else True)
        )
        short_sig = (
            (stc_sell if self.config.use_stc_filter else True)
            and (close < ema_val if self.config.use_ema_filter else True)
            and (close < self._vwap if self.config.use_vwap_filter else True)
            and (macd_sell if self.config.use_macd_filter else True)
            and (bb_sell if self.config.use_bb_filter else True)
        )

        self._prev_stc = stc_val
        self._prev_macd = macd_line
        self._prev_signal = signal_line
        self._prev_close = close
        self._prev_upper_bb = upper_bb
        self._prev_lower_bb = lower_bb
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._bb_closes.clear()
        self._exit_pending = False
        self._deferred_entry = None
