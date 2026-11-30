from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vixfix-stoch-filter-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class VixfixStochFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_std: PositiveInt = 22
    bollinger_length: PositiveInt = 20
    bollinger_mult: PositiveFloat = 2.0
    percentile_lookback: PositiveInt = 50
    highest_percentile: PositiveFloat = 0.85
    stoch_length: PositiveInt = 14
    stoch_overbought: PositiveFloat = 80.0
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    long_term_lookback: PositiveInt = 40
    medium_term_lookback: PositiveInt = 14
    entry_strength_bars: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VixfixStochFilterLong(Strategy):
    """Williams Vix Fix filtered spike entry with stochastic overbought exit.

    FMZ index 3483 (The-Multi-Period-Trading-Strategy-Based-on-Volatility-Index-and-Stochastic-Oscillator.md).
    Long on ``filteredAlert`` or ``aggressiveAlert`` (Vix Fix spike fade with price-action
    filters). Exit on ``crossover(k, d) and k > 80``. Long-only. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. One netting position: entries only while not long.

    Changelog 2026-09-26: Strategy Refactor V3. The opening order is sized by the
    shared managed capital-fraction decision against the Runtime exposure snapshot
    (legacy notional_fraction 0.3 of account balance -> leverage 1 x order_fraction
    0.3 of initial capital). Added a percent loss exit from the actual average fill
    (``stop_loss_pct``) on completed bars with a reduce-only exit latch.
    """

    def __init__(self, config: VixfixStochFilterLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._close_hist: deque[float] = deque(
            maxlen=max(config.lookback_std, config.long_term_lookback, config.entry_strength_bars) + 2,
        )
        self._low_hist: deque[float] = deque(maxlen=config.lookback_std + 2)
        self._high_hist: deque[float] = deque(maxlen=3)
        self._open_hist: deque[float] = deque(maxlen=3)
        self._wvf_hist: deque[float] = deque(maxlen=max(config.bollinger_length, config.percentile_lookback) + 2)
        self._raw_k_hist: deque[float] = deque(maxlen=int(config.stoch_length) + int(config.smooth_k))
        self._k_smooth: deque[float] = deque(maxlen=int(config.smooth_k))
        self._d_smooth: deque[float] = deque(maxlen=int(config.smooth_d))
        self._stoch_lows: deque[float] = deque(maxlen=int(config.stoch_length))
        self._stoch_highs: deque[float] = deque(maxlen=int(config.stoch_length))
        self._prev_wvf: float | None = None
        self._prev_upper: float | None = None
        self._prev_range_high: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._exit_pending = False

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        stop_hit = in_position and not self._exit_pending and self._stop_hit(bar.low.as_double())
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if is_long and state["exit_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if not is_long and state["long_entry"]:
            self._enter(bar.close.as_double())

    def _stoch_kd(self, close: float, high: float, low: float) -> tuple[float, float] | None:
        self._stoch_lows.append(low)
        self._stoch_highs.append(high)
        length = int(self.config.stoch_length)
        if len(self._stoch_lows) < length:
            return None
        lowest = min(self._stoch_lows)
        highest = max(self._stoch_highs)
        raw_k = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_k_hist.append(raw_k)
        self._k_smooth.append(raw_k)
        if len(self._k_smooth) < int(self.config.smooth_k):
            return None
        k = sum(self._k_smooth) / float(self.config.smooth_k)
        self._d_smooth.append(k)
        if len(self._d_smooth) < int(self.config.smooth_d):
            return None
        d = sum(self._d_smooth) / float(self.config.smooth_d)
        return k, d

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        self._close_hist.append(close)
        self._low_hist.append(low)
        self._high_hist.append(high)
        self._open_hist.append(open_px)

        long_entry = exit_long = False
        pd = int(self.config.lookback_std)
        if len(self._close_hist) >= pd + 1 and len(self._low_hist) >= pd:
            closes = list(self._close_hist)
            highest_close = max(closes[-pd:])
            if highest_close == 0.0:
                wvf = 0.0
            else:
                wvf = ((highest_close - low) / highest_close) * 100.0
            self._wvf_hist.append(wvf)

            bbl = int(self.config.bollinger_length)
            upper_band = range_high = float("inf")
            if len(self._wvf_hist) >= bbl:
                window = list(self._wvf_hist)[-bbl:]
                mid = sum(window) / len(window)
                stdev = sqrt(sum((x - mid) ** 2 for x in window) / len(window))
                upper_band = mid + float(self.config.bollinger_mult) * stdev
            lb = int(self.config.percentile_lookback)
            if len(self._wvf_hist) >= lb:
                range_high = max(list(self._wvf_hist)[-lb:]) * float(self.config.highest_percentile)

            prev_wvf = self._prev_wvf
            prev_upper = self._prev_upper
            prev_range_high = self._prev_range_high
            filtered = False
            filtered_aggr = False
            if prev_wvf is not None and prev_upper is not None and prev_range_high is not None:
                was_spike = prev_wvf >= prev_upper or prev_wvf >= prev_range_high
                now_cooled = wvf < upper_band and wvf < range_high
                filtered = was_spike and now_cooled
                filtered_aggr = was_spike and not now_cooled

            lows = list(self._low_hist)
            highs = list(self._high_hist)
            opens = list(self._open_hist)
            up_range = len(lows) >= 2 and len(highs) >= 2 and lows[-1] > lows[-2] and close > highs[-2]
            up_range_aggr = (
                len(closes) >= 2
                and len(opens) >= 1
                and close > closes[-2]
                and close > opens[-1]
            )
            lt = int(self.config.long_term_lookback)
            mt = int(self.config.medium_term_lookback)
            strength = int(self.config.entry_strength_bars)
            below_lt = len(closes) > lt and close < closes[-1 - lt]
            below_mt = len(closes) > mt and close < closes[-1 - mt]
            above_strength = len(closes) > strength and close > closes[-1 - strength]

            filtered_alert = up_range and above_strength and (below_lt or below_mt) and filtered
            aggressive_alert = up_range_aggr and above_strength and (below_lt or below_mt) and filtered_aggr
            long_entry = filtered_alert or aggressive_alert

            stoch = self._stoch_kd(close, high, low)
            if stoch is not None:
                k, d = stoch
                prev_k = self._prev_k
                prev_d = self._prev_d
                if prev_k is not None and prev_d is not None:
                    exit_long = _crossed_over(prev_k, prev_d, k, d) and k > float(self.config.stoch_overbought)
                self._prev_k = k
                self._prev_d = d

            self._prev_wvf = wvf
            self._prev_upper = upper_band
            self._prev_range_high = range_high

        if not trade:
            return None
        return {"long_entry": long_entry, "exit_long": exit_long}

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _stop_hit(self, low: float) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._close_hist.clear()
        self._low_hist.clear()
        self._high_hist.clear()
        self._open_hist.clear()
        self._wvf_hist.clear()
        self._raw_k_hist.clear()
        self._k_smooth.clear()
        self._d_smooth.clear()
        self._stoch_lows.clear()
        self._stoch_highs.clear()
        self._prev_wvf = None
        self._prev_upper = None
        self._prev_range_high = None
        self._prev_k = None
        self._prev_d = None
        self._exit_pending = False
