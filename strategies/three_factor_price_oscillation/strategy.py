from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


STRATEGY_SLUG = "three-factor-price-oscillation"


class ThreeFactorPriceOscillationConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_bias: PositiveFloat = 0.26
    macd_bias: PositiveFloat = 0.7
    short_lookback: PositiveInt = 3
    long_lookback: PositiveInt = 6
    take_profit: PositiveFloat = 2.0
    stop_loss: PositiveFloat = 0.7
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


@dataclass(frozen=True)
class OscillationSignals:
    """Return structure for the three source entry conditions."""

    long_volume_reversal: bool
    long_momentum_alignment: bool
    short_macd_extension: bool


class _WilderRsi:
    """Minimal Wilder RSI state matching Pine's recursive smoothing."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.reset()

    def reset(self) -> None:
        self.previous: float | None = None
        self.gains: deque[float] = deque(maxlen=self.period)
        self.losses: deque[float] = deque(maxlen=self.period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous is None:
            self.previous = close
            return None
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            weight = self.period - 1
            self.average_gain = (self.average_gain * weight + gain) / self.period
            self.average_loss = (self.average_loss * weight + loss) / self.period
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class ThreeFactorPriceOscillation(Strategy):
    """Bar-based port of FMZ 442853's three entry conditions.

    The source evaluates four-hour bars, uses fixed quantity one, permits one net
    position, and attaches absolute price-distance profit and stop exits to each
    entry. This port detects those exit levels from completed bar extremes.
    """

    def __init__(self, config: ThreeFactorPriceOscillationConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss < 0.01 or config.take_profit < 0.01:
            raise ValueError("stop_loss and take_profit distances must be >= 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(3)
        self._slow_ma = SimpleMovingAverage(10)
        self._signal_ma = SimpleMovingAverage(16)
        self._rsi = _WilderRsi(14)
        history_size = max(int(config.long_lookback) + 1, int(config.short_lookback) + 1, 2)
        self._buy_volume: deque[float] = deque(maxlen=history_size)
        self._sell_volume: deque[float] = deque(maxlen=history_size)
        self._rsi_values: deque[float] = deque(maxlen=history_size)
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._entry_price: float | None = None
        self._entry_order_ids: set[object] = set()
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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if is_long or is_short:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                # Net position without a strategy position record: exit rather than hold unprotected.
                self._latch_exit(True)
                return
            # Exit levels are measured from the actual average fill (restart-safe).
            self._entry_price = float(positions[0].avg_px_open)
            if self._exit_reached(bar, is_long=is_long, is_short=is_short):
                self._latch_exit(True)
                return
        if signals is None or self._has_pending():
            return

        wants_long = signals.long_volume_reversal or signals.long_momentum_alignment
        wants_short = signals.short_macd_extension
        close = bar.close.as_double()
        if wants_short:
            self._target(OrderSide.SELL, close, is_long=is_long, is_short=is_short)
        elif wants_long:
            self._target(OrderSide.BUY, close, is_long=is_long, is_short=is_short)

    def _target(self, side: OrderSide, price: float, *, is_long: bool, is_short: bool) -> None:
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> OscillationSignals | None:
        return self._advance_values(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            trade=trade,
        )

    def _advance_values(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        trade: bool,
    ) -> OscillationSignals | None:
        intrabar_range = high - low
        if intrabar_range == 0.0:
            buy_volume = float("nan")
            sell_volume = float("nan")
        else:
            buy_volume = volume * ((close - low) / intrabar_range)
            sell_volume = volume * ((high - close) / intrabar_range)

        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        rsi = self._rsi.update(close)
        if not (self._fast_ma.initialized and self._slow_ma.initialized):
            self._append_factor_values(buy_volume, sell_volume, rsi)
            return None

        macd = float(self._fast_ma.value) - float(self._slow_ma.value)
        self._signal_ma.update_raw(macd)
        if not self._signal_ma.initialized or rsi is None:
            self._append_factor_values(buy_volume, sell_volume, rsi)
            self._previous_macd = macd
            return None

        signal = float(self._signal_ma.value)
        previous_rsi = self._rsi_values[-1] if self._rsi_values else None
        past_rsi = self._history_value(self._rsi_values, int(self.config.short_lookback))
        enough_volume = len(self._buy_volume) >= int(self.config.long_lookback)
        volume_is_buyer_biased = False
        if enough_volume:
            lookback = int(self.config.long_lookback)
            volume_is_buyer_biased = sum(list(self._buy_volume)[-lookback:]) > sum(
                list(self._sell_volume)[-lookback:]
            )

        ready = (
            previous_rsi is not None
            and past_rsi is not None
            and self._previous_macd is not None
            and self._previous_signal is not None
            and enough_volume
        )
        if not ready:
            self._append_factor_values(buy_volume, sell_volume, rsi)
            self._previous_macd = macd
            self._previous_signal = signal
            return None

        rsi_slope = rsi - previous_rsi
        macd_slope = macd - self._previous_macd
        signal_slope = signal - self._previous_signal
        has_no_signal_bias = -float(self.config.signal_bias) < signal < float(
            self.config.signal_bias
        )
        signals = OscillationSignals(
            long_volume_reversal=(
                not volume_is_buyer_biased
                and rsi <= 41.0
                and abs(rsi - past_rsi) > 1.0
                and has_no_signal_bias
                and rsi_slope > 1.5
                and close > open_
            ),
            long_momentum_alignment=(
                volume_is_buyer_biased
                and 45.0 < rsi < 55.0
                and macd_slope > 0.0
                and signal_slope > 0.0
            ),
            short_macd_extension=(
                macd > float(self.config.macd_bias) and macd_slope > 0.0
            ),
        )
        self._append_factor_values(buy_volume, sell_volume, rsi)
        self._previous_macd = macd
        self._previous_signal = signal
        return signals if trade else None

    @staticmethod
    def _history_value(values: deque[float], offset: int) -> float | None:
        if len(values) < offset:
            return None
        value = list(values)[-offset]
        return value if isfinite(value) else None

    def _append_factor_values(
        self,
        buy_volume: float,
        sell_volume: float,
        rsi: float | None,
    ) -> None:
        self._buy_volume.append(buy_volume)
        self._sell_volume.append(sell_volume)
        if rsi is not None:
            self._rsi_values.append(rsi)

    def _exit_reached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._entry_price is None:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return high >= self._entry_price + float(self.config.take_profit) or low <= (
                self._entry_price - float(self.config.stop_loss)
            )
        if is_short:
            return low <= self._entry_price - float(self.config.take_profit) or high >= (
                self._entry_price + float(self.config.stop_loss)
            )
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_order_ids.add(order.client_order_id)
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def on_order_filled(self, event) -> None:
        if event.client_order_id in self._entry_order_ids:
            self._entry_order_ids.discard(event.client_order_id)
            self._entry_price = event.last_px.as_double()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._entry_price = None
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._signal_ma.reset()
        self._rsi.reset()
        self._buy_volume.clear()
        self._sell_volume.clear()
        self._rsi_values.clear()
        self._previous_macd = None
        self._previous_signal = None
        self._entry_price = None
        self._entry_order_ids.clear()
