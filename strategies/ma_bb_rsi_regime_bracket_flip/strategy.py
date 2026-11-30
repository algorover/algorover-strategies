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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-bb-rsi-regime-bracket-flip"


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._pending_gain = 0.0
        self._pending_loss = 0.0
        self._pending_count = 0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._pending_gain += gain
            self._pending_loss += loss
            self._pending_count += 1
            if self._pending_count < self._length:
                return None
            self._avg_gain = self._pending_gain / self._length
            self._avg_loss = self._pending_loss / self._length
        else:
            self._avg_gain = ((self._length - 1) * self._avg_gain + gain) / self._length
            self._avg_loss = ((self._length - 1) * self._avg_loss + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._pending_gain = 0.0
        self._pending_loss = 0.0
        self._pending_count = 0


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MaBbRsiRegimeBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_slow_length: PositiveInt = 50
    ma_fast_length: PositiveInt = 20
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_trend_pct: PositiveFloat = 0.06
    take_profit_range_pct: PositiveFloat = 0.04
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaBbRsiRegimeBracketFlip(Strategy):
    """MA trend and BB/RSI range entries with regime-specific brackets.

    FMZ index 5231 (Adaptive-Multi-Strategy-Dynamic-Switching-System-A-Quantitative-Trading-Strategy-Combining-Trend-Following-and-Range-Oscillation.md).
    Trend legs: price vs slow MA and fast/slow cross with 6% TP; range legs: BB stretch
    and RSI extremes with 4% TP; all use 2% stop from signal close. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-20: pending-order gate applies to entries only, not bracket exits.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces balance-based sizing). An
    opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders; the new
    side's brackets are set when it is opened. After a restart without bracket state the
    stop and (trend-regime) take-profit are rebuilt from the actual average entry price;
    a net position without a strategy position record is closed. Every exit latches
    (cancel open orders, keep closing reduce-only) until actually flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MaBbRsiRegimeBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ma_fast_length >= config.ma_slow_length:
            raise ValueError("ma_fast_length must be less than ma_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.001, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        slow = int(config.ma_slow_length)
        fast = int(config.ma_fast_length)
        bb_len = int(config.bb_length)
        self._slow_closes: deque[float] = deque(maxlen=slow)
        self._fast_closes: deque[float] = deque(maxlen=fast)
        self._bb_closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._prev_fast_ma: float | None = None
        self._prev_slow_ma: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_tp_pct = float(config.take_profit_trend_pct)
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            if exit_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if signals is None or self._has_pending():
            return
        long_sig, short_sig, use_trend_tp, close, _high, _low = signals
        self._entry_tp_pct = (
            float(self.config.take_profit_trend_pct)
            if use_trend_tp
            else float(self.config.take_profit_range_pct)
        )
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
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

    def _sma(self, window: deque[float]) -> float | None:
        if len(window) < window.maxlen:
            return None
        return sum(window) / len(window)

    def _bb(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._bb_closes) < length:
            return None
        values = list(self._bb_closes)[-length:]
        basis = sum(values) / length
        dev = float(self.config.bb_std_dev) * sqrt(sum((x - basis) ** 2 for x in values) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_fast = self._prev_fast_ma
        prior_slow = self._prev_slow_ma
        self._slow_closes.append(close)
        self._fast_closes.append(close)
        self._bb_closes.append(close)
        rsi_val = self._rsi.update(close)
        ma_slow = self._sma(self._slow_closes)
        ma_fast = self._sma(self._fast_closes)
        bands = self._bb()
        if ma_slow is None or ma_fast is None or bands is None or rsi_val is None:
            if ma_fast is not None:
                self._prev_fast_ma = ma_fast
            if ma_slow is not None:
                self._prev_slow_ma = ma_slow
            return None
        _, bb_upper, bb_lower = bands
        is_trending_up = close > ma_slow
        is_trending_down = close < ma_slow
        is_range_bound = not (is_trending_up or is_trending_down)
        long_trend = is_trending_up and close >= ma_slow * 1.02
        short_trend = is_trending_down and close <= ma_slow * 0.98
        long_cross = (
            prior_fast is not None
            and prior_slow is not None
            and _crossed_over(prior_fast, prior_slow, ma_fast, ma_slow)
        )
        short_cross = (
            prior_fast is not None
            and prior_slow is not None
            and _crossed_under(prior_fast, prior_slow, ma_fast, ma_slow)
        )
        long_range = is_range_bound and close <= bb_lower * 0.97
        short_range = is_range_bound and close >= bb_upper * 1.03
        long_rsi = is_range_bound and rsi_val < 30.0
        short_rsi = is_range_bound and rsi_val > 70.0
        self._prev_fast_ma = ma_fast
        self._prev_slow_ma = ma_slow
        long_sig = long_trend or long_cross or long_range or long_rsi
        short_sig = short_trend or short_cross or short_range or short_rsi
        use_trend_tp = long_trend or short_trend or long_cross or short_cross
        if not trade:
            return None
        return long_sig, short_sig, use_trend_tp, close, high, low

    def _set_brackets(self, close: float, *, long: bool, take_profit_pct: float) -> None:
        sl = float(self.config.stop_loss_pct)
        if long:
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + take_profit_pct)
        else:
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - take_profit_pct)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source brackets; a missing bracket is rebuilt from the actual average fill."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            entry = float(positions[0].avg_px_open) if positions else 0.0
            if entry <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._set_brackets(
                entry, long=is_long, take_profit_pct=float(self.config.take_profit_trend_pct),
            )
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._set_brackets(price, long=side == OrderSide.BUY, take_profit_pct=self._entry_tp_pct)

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
        self._slow_closes.clear()
        self._fast_closes.clear()
        self._bb_closes.clear()
        self._rsi.reset()
        self._prev_fast_ma = None
        self._prev_slow_ma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
