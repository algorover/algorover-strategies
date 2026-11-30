from __future__ import annotations

from collections import deque
from datetime import UTC, datetime, timedelta
from math import sqrt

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


STRATEGY_SLUG = "triple-confirmation-trend-tracking"


class _Ema:
    """Pine-compatible EMA seeded with the first complete simple average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _Rma:
    """Pine-compatible Wilder moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value


class _Rsi:
    def __init__(self, period: int) -> None:
        self._gains = _Rma(period)
        self._losses = _Rma(period)
        self._previous: float | None = None

    def update(self, value: float) -> float | None:
        if self._previous is None:
            self._previous = value
            return None
        change = value - self._previous
        self._previous = value
        gain = self._gains.update(max(change, 0.0))
        loss = self._losses.update(max(-change, 0.0))
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)


class _Qqe:
    """QQE state returning the smoothed RSI and trailing QQE line."""

    def __init__(self, rsi_period: int, smoothing: int, factor: float) -> None:
        wilders_period = rsi_period * 2 - 1
        self._rsi = _Rsi(rsi_period)
        self._rsi_ema = _Ema(smoothing)
        self._atr_ema = _Ema(wilders_period)
        self._dar_ema = _Ema(wilders_period)
        self._factor = factor
        self._previous_rsi_ma: float | None = None
        self._longband: float | None = None
        self._shortband: float | None = None
        self._trend = 1

    def update(self, value: float) -> tuple[float, float] | None:
        rsi_ma = self._rsi_ema.update(self._rsi.update(value))
        if rsi_ma is None:
            return None
        if self._previous_rsi_ma is None:
            self._previous_rsi_ma = rsi_ma
            return None
        prior_rsi_ma = self._previous_rsi_ma
        atr_rsi = abs(rsi_ma - prior_rsi_ma)
        self._previous_rsi_ma = rsi_ma
        ma_atr = self._atr_ema.update(atr_rsi)
        dar_value = self._dar_ema.update(ma_atr)
        if dar_value is None:
            return None
        dar = dar_value * self._factor
        new_long = rsi_ma - dar
        new_short = rsi_ma + dar
        prior_long = self._longband
        prior_short = self._shortband
        if prior_long is None or prior_short is None:
            self._longband = new_long
            self._shortband = new_short
            return rsi_ma, self._longband

        self._longband = (
            max(prior_long, new_long)
            if prior_rsi_ma > prior_long and rsi_ma > prior_long
            else new_long
        )
        self._shortband = (
            min(prior_short, new_short)
            if prior_rsi_ma < prior_short and rsi_ma < prior_short
            else new_short
        )
        crossed_above_short = prior_rsi_ma <= prior_short and rsi_ma > prior_short
        crossed_below_long = prior_rsi_ma >= prior_long and rsi_ma < prior_long
        if crossed_above_short:
            self._trend = 1
        elif crossed_below_long:
            self._trend = -1
        line = self._longband if self._trend == 1 else self._shortband
        return rsi_ma, line


class _SuperTrend:
    def __init__(self, period: int, multiplier: float) -> None:
        self._atr = _Rma(period)
        self._multiplier = multiplier
        self._previous_close: float | None = None
        self._up: float | None = None
        self._down: float | None = None
        self.trend = 1

    def update(self, high: float, low: float, close: float) -> int | None:
        previous_close = self._previous_close
        tr = high - low
        if previous_close is not None:
            tr = max(tr, abs(high - previous_close), abs(low - previous_close))
        atr = self._atr.update(tr)
        self._previous_close = close
        if atr is None:
            return None
        raw_up = (high + low) / 2.0 - self._multiplier * atr
        raw_down = (high + low) / 2.0 + self._multiplier * atr
        prior_up = raw_up if self._up is None else self._up
        prior_down = raw_down if self._down is None else self._down
        prior_trend = self.trend
        prior_close = close if previous_close is None else previous_close
        self._up = max(raw_up, prior_up) if prior_close > prior_up else raw_up
        self._down = min(raw_down, prior_down) if prior_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        return self.trend


class TripleConfirmationTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 52
    ma_smoothing: PositiveInt = 10
    atr_period: PositiveInt = 9
    atr_multiplier: PositiveFloat = 3.9
    rsi_period: PositiveInt = 6
    rsi_smoothing: PositiveInt = 5
    qqe_factor: PositiveFloat = 3.0
    qqe_threshold: PositiveFloat = 3.0
    bb_length: PositiveInt = 50
    bb_multiplier: PositiveFloat = 0.35
    rsi2_period: PositiveInt = 6
    rsi2_smoothing: PositiveInt = 5
    qqe2_factor: PositiveFloat = 1.61
    qqe2_threshold: PositiveFloat = 3.0
    reward_ratio: PositiveFloat = 1.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0223221


class TripleConfirmationTrendTracking(Strategy):
    """Port of FMZ 443134 with its three-way trend confirmation.

    The source enters only during 09:16-12:00 in the exchange timezone. Binance
    bars use UTC, so the same fixed UTC session is applied here. A long stop is
    the smoothed Heikin-Ashi high and a short stop is its smoothed low; targets
    preserve the source reward multiple. Stop checks take precedence when both
    stop and target lie inside one bar.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 ETH
    order maps to order_fraction 0.0186018 of initial_capital 100000 at leverage 1
    (median ETH daily close 1860.17, 2026-05-22..2026-08-20). The source smoothed
    Heikin-Ashi stop is kept as the loss exit; it cancels open orders and latches
    reduce-only closes until flat with nothing pending. A position without a recorded
    stop (e.g. after a restart) is closed through the same latch because the stop level
    is not a fixed distance. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending (the source
    closed and opened in one bar).
    """

    def __init__(self, config: TripleConfirmationTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None
        self._ha_open: float | None = None
        self._previous_ha_close = 0.0
        self._ma_open = _Ema(int(config.ma_period))
        self._ma_close = _Ema(int(config.ma_period))
        self._ma_high = _Ema(int(config.ma_period))
        self._ma_low = _Ema(int(config.ma_period))
        self._smooth_open = _Ema(int(config.ma_smoothing))
        self._smooth_close = _Ema(int(config.ma_smoothing))
        self._smooth_high = _Ema(int(config.ma_smoothing))
        self._smooth_low = _Ema(int(config.ma_smoothing))
        self._supertrend = _SuperTrend(int(config.atr_period), float(config.atr_multiplier))
        self._qqe1 = _Qqe(
            int(config.rsi_period), int(config.rsi_smoothing), float(config.qqe_factor)
        )
        self._qqe2 = _Qqe(
            int(config.rsi2_period), int(config.rsi2_smoothing), float(config.qqe2_factor)
        )
        self._qqe_line_history: deque[float] = deque(maxlen=int(config.bb_length))
        self._last_entry_side: OrderSide | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._advance(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._stop_price = None
            self._target_price = None
        if signal is None or self._has_pending():
            return
        if is_long and self._target_price is not None and high >= self._target_price:
            self._close_position()
            return
        if is_short and self._target_price is not None and low <= self._target_price:
            self._close_position()
            return

        side = signal["side"]
        if side is None or not signal["in_session"]:
            return
        close = float(signal["close"])
        stop = float(signal["stop"])
        if side == OrderSide.BUY and self._last_entry_side != OrderSide.BUY and not is_long:
            self._stage(OrderSide.BUY, close, stop)
            self._last_entry_side = side
        elif side == OrderSide.SELL and self._last_entry_side != OrderSide.SELL and not is_short:
            self._stage(OrderSide.SELL, close, stop)
            self._last_entry_side = side

    def _advance(self, bar: Bar) -> dict[str, object] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        ha_close = (open_price + high + low + close) / 4.0
        ha_open = (open_price + close) / 2.0 if self._ha_open is None else (
            self._ha_open + self._previous_ha_close
        ) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        self._ha_open = ha_open
        self._previous_ha_close = ha_close

        smooth_open = self._smooth_open.update(self._ma_open.update(ha_open))
        smooth_close = self._smooth_close.update(self._ma_close.update(ha_close))
        smooth_high = self._smooth_high.update(self._ma_high.update(ha_high))
        smooth_low = self._smooth_low.update(self._ma_low.update(ha_low))
        trend = self._supertrend.update(high, low, close)
        qqe1 = self._qqe1.update(close)
        qqe2 = self._qqe2.update(close)
        if None in (smooth_open, smooth_close, smooth_high, smooth_low, trend):
            return None
        if qqe1 is None or qqe2 is None:
            return None

        rsi1, qqe_line = qqe1
        rsi2, _ = qqe2
        self._qqe_line_history.append(qqe_line - 50.0)
        if len(self._qqe_line_history) < int(self.config.bb_length):
            return None
        values = list(self._qqe_line_history)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((value - basis) ** 2 for value in values) / len(values))
        upper = basis + float(self.config.bb_multiplier) * deviation
        lower = basis - float(self.config.bb_multiplier) * deviation
        qqe_bullish = (
            rsi2 - 50.0 > float(self.config.qqe2_threshold) and rsi1 - 50.0 > upper
        )
        qqe_bearish = (
            rsi2 - 50.0 < -float(self.config.qqe2_threshold) and rsi1 - 50.0 < lower
        )
        heikin_bullish = smooth_close >= smooth_open
        in_session = self._in_source_session(bar.ts_event)

        side: OrderSide | None = None
        stop: float | None = None
        if heikin_bullish and qqe_bullish and trend == 1 and low > smooth_high:
            side = OrderSide.BUY
            stop = smooth_high
        elif not heikin_bullish and qqe_bearish and trend == -1 and high < smooth_low:
            side = OrderSide.SELL
            stop = smooth_low
        return {
            "side": side,
            "stop": stop,
            "close": close,
            "in_session": in_session,
        }

    @staticmethod
    def _in_source_session(timestamp_ns: int) -> bool:
        current = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC)
        minutes = current.hour * 60 + current.minute
        return 9 * 60 + 16 <= minutes < 12 * 60

    def _set_exit_prices(self, close: float, stop: float, side: OrderSide) -> None:
        self._stop_price = stop
        reward = float(self.config.reward_ratio)
        if side == OrderSide.BUY:
            self._target_price = close + reward * (close - stop)
        else:
            self._target_price = close - reward * (stop - close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, close: float, stop: float) -> bool:
        quantity = self._qty(close)
        if quantity is None:
            return False
        self._set_exit_prices(close, stop, side)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source smoothed Heikin-Ashi stop; a position without a recorded stop is closed."""
        if self._stop_price is None:
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = None
        self._target_price = None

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

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
