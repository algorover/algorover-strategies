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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-indicator-momentum-reversal"


class TripleIndicatorMomentumReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_heikin_ashi: bool = True
    is_crypto: bool = True
    cci_period: PositiveInt = 20
    atr_multiplier: PositiveFloat = 2.0
    atr_period: PositiveInt = 5
    trend_lookback: PositiveInt = 17
    bb_length: PositiveInt = 10
    bb_multiplier: PositiveFloat = 2.0
    kc_length: PositiveInt = 10
    kc_multiplier: PositiveFloat = 1.5
    use_true_range: bool = True
    squeeze_lookback: PositiveInt = 14
    cdv_heikin_ashi: bool = True
    cdv_lookback: PositiveInt = 14
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 6.0
    trade_direction: str = "long_short"
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _SignalEngine:
    """Reproduce the three Pine indicators with bar-close state transitions."""

    def __init__(self, config: TripleIndicatorMomentumReversalConfig) -> None:
        self.config = config
        capacity = max(int(config.cci_period), int(config.kc_length), int(config.bb_length))
        self._ha_closes: deque[float] = deque(maxlen=capacity)
        self._ha_highs: deque[float] = deque(maxlen=int(config.kc_length))
        self._ha_lows: deque[float] = deque(maxlen=int(config.kc_length))
        self._true_ranges: deque[float] = deque(maxlen=max(int(config.atr_period), int(config.kc_length)))
        self._kc_ranges: deque[float] = deque(maxlen=int(config.kc_length))
        self._linreg_values: deque[float] = deque(maxlen=int(config.kc_length))
        self._previous_native_close: float | None = None
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self._magic_trend = 0.0
        self._cum_delta = 0.0
        self._previous_cum_delta: float | None = None
        self._previous_cdv_ha_open: float | None = None
        self._previous_cdv_ha_close: float | None = None
        self._trend_since_long: int | None = None
        self._trend_since_short: int | None = None
        self._squeeze_since_long: int | None = None
        self._squeeze_since_short: int | None = None
        self._cdv_since_long: int | None = None
        self._cdv_since_short: int | None = None
        self.current_close = 0.0

    @staticmethod
    def _bars_since(previous: int | None, condition: bool) -> int | None:
        if condition:
            return 0
        return None if previous is None else previous + 1

    @staticmethod
    def _sma(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        recent = list(values)[-length:]
        return sum(recent) / length

    @staticmethod
    def _cci(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        recent = list(values)[-length:]
        mean = sum(recent) / length
        deviation = sum(abs(value - mean) for value in recent) / length
        return 0.0 if deviation == 0.0 else (recent[-1] - mean) / (0.015 * deviation)

    @staticmethod
    def _linear_regression(values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        recent = list(values)[-length:]
        x_mean = (length - 1) / 2.0
        y_mean = sum(recent) / length
        denominator = sum((index - x_mean) ** 2 for index in range(length))
        slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(recent))
        slope = 0.0 if denominator == 0.0 else slope / denominator
        return y_mean + slope * (length - 1 - x_mean)

    def update(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> tuple[bool, bool] | None:
        ha_close = (open_ + high + low + close) / 4.0 if self.config.use_heikin_ashi else close
        if self.config.use_heikin_ashi:
            if self._previous_ha_open is None or self._previous_ha_close is None:
                ha_open = (open_ + ha_close) / 2.0
            else:
                ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
            ha_high = max(high, ha_open, ha_close)
            ha_low = min(low, ha_open, ha_close)
        else:
            ha_open, ha_high, ha_low = open_, high, low
        self.current_close = ha_close
        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close

        true_range = high - low
        if self._previous_native_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_native_close),
                abs(low - self._previous_native_close),
            )
        self._previous_native_close = close
        self._true_ranges.append(true_range)
        self._kc_ranges.append(true_range if self.config.use_true_range else ha_high - ha_low)
        self._ha_closes.append(ha_close)
        self._ha_highs.append(ha_high)
        self._ha_lows.append(ha_low)

        cci = self._cci(self._ha_closes, int(self.config.cci_period))
        atr = self._sma(self._true_ranges, int(self.config.atr_period))
        trend_long = trend_short = False
        if cci is not None and atr is not None:
            if cci >= 0.0:
                self._magic_trend = max(self._magic_trend, ha_low - atr * float(self.config.atr_multiplier))
            else:
                candidate = ha_high + atr * float(self.config.atr_multiplier)
                self._magic_trend = candidate if candidate <= self._magic_trend else self._magic_trend
            crypto_offset = 5.0 if self.config.is_crypto else 0.0
            trend_long = cci >= 0.0 and ha_close > self._magic_trend + crypto_offset
            trend_short = cci < 0.0 and ha_close < self._magic_trend - crypto_offset
        self._trend_since_long = self._bars_since(self._trend_since_long, trend_long)
        self._trend_since_short = self._bars_since(self._trend_since_short, trend_short)
        trend_long_signal = trend_long and self._trend_since_short is not None and self._trend_since_short > self.config.trend_lookback
        trend_short_signal = trend_short and self._trend_since_long is not None and self._trend_since_long > self.config.trend_lookback

        kc_length = int(self.config.kc_length)
        basis = self._sma(self._ha_closes, int(self.config.bb_length))
        kc_mean = self._sma(self._ha_closes, kc_length)
        range_mean = self._sma(self._kc_ranges, kc_length)
        squeeze_value: float | None = None
        if basis is not None and kc_mean is not None and range_mean is not None and len(self._ha_closes) >= int(self.config.bb_length):
            bb_values = list(self._ha_closes)[-int(self.config.bb_length):]
            variance = sum((value - basis) ** 2 for value in bb_values) / int(self.config.bb_length)
            # The FMZ source uses kc_multiplier for Bollinger deviation; preserve that behavior.
            deviation = float(self.config.kc_multiplier) * sqrt(variance)
            _ = (
                basis + deviation,
                basis - deviation,
                kc_mean + range_mean * float(self.config.kc_multiplier),
                kc_mean - range_mean * float(self.config.kc_multiplier),
            )
            midpoint = ((max(self._ha_highs) + min(self._ha_lows)) / 2.0 + kc_mean) / 2.0
            self._linreg_values.append(ha_close - midpoint)
            squeeze_value = self._linear_regression(self._linreg_values, kc_length)
        squeeze_long = squeeze_value is not None and squeeze_value > 0.0
        squeeze_short = squeeze_value is not None and squeeze_value < 0.0
        self._squeeze_since_long = self._bars_since(self._squeeze_since_long, squeeze_long)
        self._squeeze_since_short = self._bars_since(self._squeeze_since_short, squeeze_short)
        squeeze_long_signal = squeeze_long and self._squeeze_since_short is not None and self._squeeze_since_short > self.config.squeeze_lookback
        squeeze_short_signal = squeeze_short and self._squeeze_since_long is not None and self._squeeze_since_long > self.config.squeeze_lookback

        top_wick = ha_high - max(ha_open, ha_close)
        bottom_wick = min(ha_open, ha_close) - ha_low
        body = abs(ha_close - ha_open)
        denominator = top_wick + bottom_wick + body
        weighted_body = 2.0 * body if ha_open <= ha_close else 0.0
        rate = 0.5 if denominator == 0.0 else 0.5 * (top_wick + bottom_wick + weighted_body) / denominator
        if ha_close < ha_open:
            weighted_body = 2.0 * body
            rate = 0.5 if denominator == 0.0 else 0.5 * (top_wick + bottom_wick + weighted_body) / denominator
        self._cum_delta += volume * rate if ha_close >= ha_open else -volume * rate
        cdv_long = cdv_short = False
        if self._previous_cum_delta is not None:
            cdv_open = self._previous_cum_delta
            cdv_close = self._cum_delta
            cdv_high = max(cdv_open, cdv_close)
            cdv_low = min(cdv_open, cdv_close)
            cdv_ha_close = (cdv_open + cdv_high + cdv_low + cdv_close) / 4.0
            if self._previous_cdv_ha_open is None or self._previous_cdv_ha_close is None:
                cdv_ha_open = (cdv_open + cdv_close) / 2.0
            else:
                cdv_ha_open = (self._previous_cdv_ha_open + self._previous_cdv_ha_close) / 2.0
            self._previous_cdv_ha_open = cdv_ha_open
            self._previous_cdv_ha_close = cdv_ha_close
            comparison_open = cdv_ha_open if self.config.cdv_heikin_ashi else cdv_open
            comparison_close = cdv_ha_close if self.config.cdv_heikin_ashi else cdv_close
            cdv_long = comparison_open <= comparison_close
            cdv_short = comparison_open > comparison_close
        self._previous_cum_delta = self._cum_delta
        self._cdv_since_long = self._bars_since(self._cdv_since_long, cdv_long)
        self._cdv_since_short = self._bars_since(self._cdv_since_short, cdv_short)
        cdv_long_signal = cdv_long and self._cdv_since_short is not None and self._cdv_since_short > self.config.cdv_lookback
        cdv_short_signal = cdv_short and self._cdv_since_long is not None and self._cdv_since_long > self.config.cdv_lookback

        if cci is None or squeeze_value is None:
            return None
        return (
            trend_long_signal and squeeze_long_signal and cdv_long_signal,
            trend_short_signal and squeeze_short_signal and cdv_short_signal,
        )


class TripleIndicatorMomentumReversal(Strategy):
    """Trend Magic, Squeeze Momentum, and cumulative delta reversal strategy.

    Strategy Refactor V3 (2026-09-26): the source sized every entry from the full account
    balance x ``leverage`` 1; that maps to ``leverage`` 1 x ``order_fraction`` 1.0 of
    initial capital under the shared managed decision with the Runtime exposure snapshot
    (envelope 1.0, so new entries are rejected while current equity is below initial
    capital). A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders. The source close-based
    ``stop_loss_pct`` exit latches reduce-only closes until flat; after a restart the
    entry reference is rebuilt from the actual average fill.
    """

    def __init__(self, config: TripleIndicatorMomentumReversalConfig) -> None:
        super().__init__(config)
        if config.trade_direction not in {"long_short", "long_only", "short_only"}:
            raise ValueError("trade_direction must be long_short, long_only, or short_only")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalEngine(config)
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        close = bar.close.as_double()
        signal_close = self._signals.current_close
        high = bar.high.as_double()
        low = bar.low.as_double()
        if in_position:
            if self._entry_price <= 0.0:
                # Restart without local entry state: rebuild from the actual average fill.
                entry = self._position_entry()
                if entry is None:
                    self._latch_exit(True)
                    return
                self._entry_price = entry
            take_fraction = float(self.config.take_profit_pct) / 100.0
            stop_fraction = float(self.config.stop_loss_pct) / 100.0
            take_hit = (is_long and high >= self._entry_price * (1.0 + take_fraction)) or (
                is_short and low <= self._entry_price * (1.0 - take_fraction)
            )
            stop_hit = (is_long and signal_close < self._entry_price * (1.0 - stop_fraction)) or (
                is_short and signal_close > self._entry_price * (1.0 + stop_fraction)
            )
            if stop_hit:
                self._entry_price = 0.0
                self._latch_exit(True)
                return
            if take_hit:
                self.close_all_positions(instrument_id, reduce_only=True)
                self._entry_price = 0.0
                return
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        side = None
        if long_signal and self.config.trade_direction != "short_only" and not is_long:
            side = OrderSide.BUY
        elif short_signal and self.config.trade_direction != "long_only" and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, signal_close, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, signal_close, close)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        return self._signals.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            bar.volume.as_double(),
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = 0.0
        if self._deferred_entry is None:
            return
        side, price, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, close)

    def _position_entry(self) -> float | None:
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
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, close: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._entry_price = close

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
        self._signals = _SignalEngine(self.config)
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
