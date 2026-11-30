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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wavetrend-ema-ribbon-risk-bracket-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wave_trend_ci(source: float, esa: float, deviation: float) -> float:
    if deviation <= 0.0:
        return 0.0
    return (source - esa) / (0.015 * deviation)


class WavetrendEmaRibbonRiskBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    wt_channel_length: PositiveInt = 9
    wt_average_length: PositiveInt = 13
    wt_ma_length: PositiveInt = 3
    ema1_length: PositiveInt = 5
    ema2_length: PositiveInt = 11
    ema3_length: PositiveInt = 15
    ema4_length: PositiveInt = 18
    ema5_length: PositiveInt = 21
    ema6_length: PositiveInt = 24
    ema7_length: PositiveInt = 28
    ema8_length: PositiveInt = 34
    long_rr_mult: PositiveFloat = 2.0
    short_rr_mult: PositiveFloat = 3.0
    fallback_stop_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class WavetrendEmaRibbonRiskBracketFlip(Strategy):
    """WaveTrend plus EMA ribbon fusion with swing-risk brackets.

    FMZ index 5715 (VuManChu Cipher A Strategy). Long on EMA2/EMA8 cross or blue
    triangle (EMA2/EMA3 cross) when not blood diamond; short on EMA8/EMA2 cross
    or blood diamond (WT cross down + EMA1/EMA2 crossunder). Stops at prior
    opposite-signal extreme; TP at 2x/3x risk. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    2026-08-21 review: fix WT cross to compare prior-bar wt2 (was overwritten with
    current wt2 before crossover check, breaking blood-diamond short signals).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    stop/target bracket is recorded when the entry order is sized and submitted; a stop or
    target hit cancels orders and latches reduce-only closes until flat with nothing
    pending. After a restart an open position without a bracket record gets its stop
    rebuilt from the actual average entry with ``fallback_stop_pct`` (target at the same
    RR multiple); a net position without a strategy position record is closed. A reversal
    closes first and opens the new side only once flat with nothing pending.
    """

    def __init__(self, config: WavetrendEmaRibbonRiskBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.fallback_stop_pct <= 99.99:
            raise ValueError("fallback_stop_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._deviation: float | None = None
        self._wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.wt_ma_length))
        self._emas: list[float | None] = [None] * 8
        self._prev_emas: list[float | None] = [None] * 8
        self._prev_wt2: float | None = None
        self._last_long_price: float | None = None
        self._last_short_price: float | None = None
        self._highest_since_last_long: float | None = None
        self._lowest_since_last_short: float | None = None
        self._stop_price = 0.0
        self._target_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if signals is not None:
            if self._last_long_price is not None:
                self._highest_since_last_long = max(
                    high,
                    self._highest_since_last_long if self._highest_since_last_long is not None else high,
                )
            if self._last_short_price is not None:
                self._lowest_since_last_short = min(
                    low,
                    self._lowest_since_last_short if self._lowest_since_last_short is not None else low,
                )

        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_sig, short_sig = signals
        fb = float(self.config.fallback_stop_pct) / 100.0
        side = None
        closing = False
        if long_sig and not is_long:
            closing = is_short
            self._last_long_price = close
            self._highest_since_last_long = high
            stop = self._lowest_since_last_short if self._lowest_since_last_short is not None else close * (1.0 - fb)
            risk = abs(close - stop)
            side, target = OrderSide.BUY, close + risk * float(self.config.long_rr_mult)
        elif short_sig and not is_short:
            closing = is_long
            self._last_short_price = close
            self._lowest_since_last_short = low
            stop = self._highest_since_last_long if self._highest_since_last_long is not None else close * (1.0 + fb)
            risk = abs(stop - close)
            side, target = OrderSide.SELL, close - risk * float(self.config.short_rr_mult)
        if side is None:
            return
        if closing:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close, stop, target)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, stop, target)

    def _bracket_exit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Stop/target check; rebuilds a missing bracket from the actual average entry."""
        side = 1 if is_long else -1
        if self._bracket_side != side:
            entry = self._avg_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            fb = float(self.config.fallback_stop_pct) / 100.0
            if is_long:
                stop = entry * (1.0 - fb)
                target = entry + (entry - stop) * float(self.config.long_rr_mult)
            else:
                stop = entry * (1.0 + fb)
                target = entry - (stop - entry) * float(self.config.short_rr_mult)
            self._stop_price, self._target_price, self._bracket_side = stop, target, side
        return self._bracket_hit(high, low, is_long=is_long)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            if high >= self._target_price:
                return True
            return low <= self._stop_price
        if low <= self._target_price:
            return True
        return high >= self._stop_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = (high + low + close) / 3.0
        ch = int(self.config.wt_channel_length)
        avg = int(self.config.wt_average_length)

        self._esa = _ema_next(self._esa, source, ch)
        self._deviation = _ema_next(self._deviation, abs(source - self._esa), ch)
        if self._esa is None or self._deviation is None:
            return None
        ci = _wave_trend_ci(source, self._esa, self._deviation)
        prev_wt1 = self._wt1
        prev_wt2 = self._prev_wt2
        self._wt1 = _ema_next(self._wt1, ci, avg)
        if self._wt1 is None:
            return None
        self._wt1_history.append(self._wt1)
        if len(self._wt1_history) < int(self.config.wt_ma_length):
            return None
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        self._prev_wt2 = wt2

        lengths = [
            int(self.config.ema1_length),
            int(self.config.ema2_length),
            int(self.config.ema3_length),
            int(self.config.ema4_length),
            int(self.config.ema5_length),
            int(self.config.ema6_length),
            int(self.config.ema7_length),
            int(self.config.ema8_length),
        ]
        if trade:
            self._prev_emas = list(self._emas)
        for i, length in enumerate(lengths):
            self._emas[i] = _ema_next(self._emas[i], close, length)
        if any(v is None for v in self._emas):
            return None
        if not trade:
            return None
        if prev_wt1 is None or prev_wt2 is None:
            return None
        if any(v is None for v in self._prev_emas):
            return None

        ema1, ema2, ema3, _, _, _, _, ema8 = self._emas
        p1, p2, p3, _, _, _, _, p8 = self._prev_emas
        assert ema1 is not None and ema2 is not None and ema3 is not None and ema8 is not None
        assert p1 is not None and p2 is not None and p3 is not None and p8 is not None

        wt_cross = (
            _crossed_over(prev_wt1, prev_wt2, self._wt1, wt2)
            or _crossed_under(prev_wt1, prev_wt2, self._wt1, wt2)
        )
        wt_cross_down = wt2 - self._wt1 >= 0.0
        long_ema = _crossed_over(p2, p8, ema2, ema8)
        short_ema = _crossed_over(p8, p2, ema8, ema2)
        red_cross = _crossed_under(p1, p2, ema1, ema2)
        blue_triangle = _crossed_over(p2, p3, ema2, ema3)
        blood_diamond = wt_cross and wt_cross_down and red_cross
        long_sig = long_ema or (blue_triangle and not blood_diamond)
        short_sig = short_ema or blood_diamond
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, stop: float, target: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._stop_price = stop
        self._target_price = target
        self._bracket_side = 1 if side == OrderSide.BUY else -1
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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._bracket_side = 0
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._esa = None
        self._deviation = None
        self._wt1 = None
        self._wt1_history.clear()
        self._emas = [None] * 8
        self._prev_emas = [None] * 8
        self._prev_wt2 = None
        self._last_long_price = None
        self._last_short_price = None
        self._highest_since_last_long = None
        self._lowest_since_last_short = None
        self._stop_price = 0.0
        self._target_price = 0.0
        self._bracket_side = 0
        self._exit_pending = False
        self._deferred_entry = None
