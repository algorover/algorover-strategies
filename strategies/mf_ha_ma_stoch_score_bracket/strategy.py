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

STRATEGY_SLUG = "mf-ha-ma-stoch-score-bracket"


def _stoch_raw(close: float, highs: tuple[float, ...], lows: tuple[float, ...]) -> float | None:
    if not highs:
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


class MfHaMaStochScoreBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 20
    slow_ma_length: PositiveInt = 50
    filter_ma_length: PositiveInt = 200
    stoch_length: PositiveInt = 10
    stoch_smooth_k: PositiveInt = 3
    stoch_smooth_d: PositiveInt = 3
    show_bullish_signal: bool = True
    show_bearish_signal: bool = False
    take_profit_pct: PositiveFloat = 0.025
    profit_loss_ratio: PositiveFloat = 1.4
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MfHaMaStochScoreBracket(Strategy):
    """HA, MA stack, and Stochastic multi-factor score entries with percent bracket.

    FMZ index 3834 (Multi-Factor-Combination-Strategy-with-Adaptive-Moving-Average.md).
    Pine enters when ``bullishCriteria > 1`` (at least two of three factors). Default
    ``showBear=false`` disables shorts. Heikin Ashi uses synthetic OHLC from regular
    bars. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-17: fixed short bracket price orientation when ``show_bearish_signal`` is enabled.

    Managed runtime contract (2026-09-26, Strategy Refactor V3): every opening is sized
    by the shared capital-fraction decision against the Runtime exposure snapshot. The
    bracket (take profit ``take_profit_pct``, stop ``take_profit_pct / profit_loss_ratio``
    from the entry close) is checked side-aware on completed bars; a hit latches (cancel
    orders, keep closing reduce-only) until actually flat with nothing pending. After a
    restart without a recorded bracket it is rebuilt from the actual average entry
    (``avg_px_open``), or the position is closed through the latch. An opposite signal
    (shorts only when enabled) closes first and opens only in ``on_position_closed``
    once flat with no pending orders.
    """

    def __init__(self, config: MfHaMaStochScoreBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= float(config.take_profit_pct) < 1.0:
            raise ValueError("take_profit_pct must be at least 0.001 and below 1")
        if not 0.1 <= float(config.profit_loss_ratio) <= 100.0:
            raise ValueError("profit_loss_ratio must be between 0.1 and 100")
        if float(config.take_profit_pct) / float(config.profit_loss_ratio) >= 1.0:
            raise ValueError("stop distance take_profit_pct / profit_loss_ratio must be below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_length))
        self._filter_ma = ExponentialMovingAverage(int(config.filter_ma_length))
        stoch_len = int(config.stoch_length)
        self._highs: deque[float] = deque(maxlen=stoch_len)
        self._lows: deque[float] = deque(maxlen=stoch_len)
        self._stoch_raw_vals: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._k_series: deque[float] = deque(maxlen=int(config.stoch_smooth_d))
        self._k_hist: deque[float] = deque(maxlen=2)
        self._d_hist: deque[float] = deque(maxlen=2)
        self._ha_opens: deque[float] = deque(maxlen=3)
        self._ha_closes: deque[float] = deque(maxlen=3)
        self._ha_open = 0.0
        self._k = 0.0
        self._d = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._bracket_hit(high, low, is_long):
            self._reset_brackets()
            self._exit_pending = True

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short and self.config.show_bearish_signal:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _bracket_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Side-aware bracket check; rebuilt from the actual average entry after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a recoverable entry: exit rather than hold unprotected.
                return True
            self._set_brackets_from_entry(avg, is_long=is_long)
        if is_long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        ha_close = (open_px + high + low + close) / 4.0
        if self._ha_closes:
            ha_open = (self._ha_opens[-1] + self._ha_closes[-1]) / 2.0
        else:
            ha_open = (open_px + close) / 2.0
        self._ha_opens.append(ha_open)
        self._ha_closes.append(ha_close)

        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._filter_ma.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        raw = _stoch_raw(close, tuple(self._highs), tuple(self._lows))
        if raw is not None:
            self._stoch_raw_vals.append(raw)
            if self._stoch_raw_vals:
                self._k = sum(self._stoch_raw_vals) / len(self._stoch_raw_vals)
                self._k_series.append(self._k)
                self._k_hist.append(self._k)
            if len(self._k_series) >= int(self.config.stoch_smooth_d):
                self._d = sum(self._k_series) / len(self._k_series)
                self._d_hist.append(self._d)

        long_sig = False
        short_sig = False
        if (
            self._fast_ma.initialized
            and self._slow_ma.initialized
            and self._filter_ma.initialized
            and len(self._ha_closes) >= 3
            and len(self._k_hist) >= 2
            and len(self._d_hist) >= 2
        ):
            bullish = 0
            bearish = 0
            ha_o0, ha_o1, ha_o2 = self._ha_opens[-3], self._ha_opens[-2], self._ha_opens[-1]
            ha_c0, ha_c1, ha_c2 = self._ha_closes[-3], self._ha_closes[-2], self._ha_closes[-1]
            if ha_o1 < ha_c1 and ha_o2 < ha_c2 and ha_o0 >= ha_c0:
                bullish += 1
            if ha_o1 >= ha_c1 and ha_o2 >= ha_c2 and ha_o0 < ha_c0:
                bearish += 1
            fast = float(self._fast_ma.value)
            slow = float(self._slow_ma.value)
            filt = float(self._filter_ma.value)
            if fast > slow > filt:
                bullish += 1
            if fast < slow < filt:
                bearish += 1
            k_prev, k_now = self._k_hist[-2], self._k_hist[-1]
            d_prev, d_now = self._d_hist[-2], self._d_hist[-1]
            if k_now > d_now and k_now > k_prev and d_now > d_prev:
                bullish += 1
            if k_now < d_now and k_now < k_prev and d_now < d_prev:
                bearish += 1
            if self.config.show_bullish_signal and bullish > 1:
                long_sig = True
            if self.config.show_bearish_signal and bearish > 1:
                short_sig = True

        return long_sig, short_sig

    def _set_brackets_from_entry(self, entry: float, *, is_long: bool) -> None:
        tp = float(self.config.take_profit_pct)
        sl = tp / float(self.config.profit_loss_ratio)
        if is_long:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _reset_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._set_brackets_from_entry(price, is_long=side == OrderSide.BUY)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._highs.clear()
        self._lows.clear()
        self._stoch_raw_vals.clear()
        self._k_series.clear()
        self._k_hist.clear()
        self._d_hist.clear()
        self._ha_opens.clear()
        self._ha_closes.clear()
        self._reset_brackets()
        self._exit_pending = False
        self._deferred_entry = None
