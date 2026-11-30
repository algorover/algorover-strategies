from __future__ import annotations

from datetime import UTC
from datetime import datetime
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multiple-indicator-quantitative-trading"


class SourceEma:
    """Calculate a Pine-compatible EMA seeded from the first source value."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderRma:
    """Calculate Pine's RMA with a simple-average seed."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceRsi:
    """Calculate RSI with the same Wilder smoothing used by Pine."""

    def __init__(self, period: int) -> None:
        self._gain = WilderRma(period)
        self._loss = WilderRma(period)
        self._previous: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self._previous is not None:
            change = close - self._previous
            gain = self._gain.update(max(change, 0.0))
            loss = self._loss.update(max(-change, 0.0))
            if gain is not None and loss is not None:
                self.value = 100.0 if loss == 0.0 else 100.0 - 100.0 / (1.0 + gain / loss)
        self._previous = close

    def reset(self) -> None:
        self._gain.reset()
        self._loss.reset()
        self._previous = None
        self.value = None


class SourceAdx:
    """Calculate the source ADX with independent DI and smoothing periods."""

    def __init__(self, di_length: int, smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        smoothed_tr = self._tr.update(true_range)
        if self._previous_high is not None and self._previous_low is not None:
            up = high - self._previous_high
            down = self._previous_low - low
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if smoothed_tr and plus_rma is not None and minus_rma is not None:
                plus = 100.0 * plus_rma / smoothed_tr
                minus = 100.0 * minus_rma / smoothed_tr
                total = plus + minus
                self.value = self._adx.update(100.0 * abs(plus - minus) / (total if total else 1.0))
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.value = None


class SourceSupertrend:
    """Reproduce the source's recursive ATR channel and trend transitions."""

    def __init__(self, period: int, multiplier: float) -> None:
        self._atr = WilderRma(period)
        self.multiplier = multiplier
        self._previous_close: float | None = None
        self._previous_up: float | None = None
        self._previous_down: float | None = None
        self.trend = 1

    @property
    def initialized(self) -> bool:
        return self._previous_up is not None and self._previous_down is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        atr = self._atr.update(true_range)
        if atr is None:
            self._previous_close = close
            return
        source = (high + low) / 2.0
        up = source - self.multiplier * atr
        down = source + self.multiplier * atr
        if self._previous_up is not None and self._previous_close is not None:
            if self._previous_close > self._previous_up:
                up = max(up, self._previous_up)
        if self._previous_down is not None and self._previous_close is not None:
            if self._previous_close < self._previous_down:
                down = min(down, self._previous_down)
        if self._previous_up is not None and self._previous_down is not None:
            if self.trend == -1 and close > self._previous_down:
                self.trend = 1
            elif self.trend == 1 and close < self._previous_up:
                self.trend = -1
        self._previous_up = up
        self._previous_down = down
        self._previous_close = close

    def reset(self) -> None:
        self._atr.reset()
        self._previous_close = None
        self._previous_up = None
        self._previous_down = None
        self.trend = 1


class SourceVwap:
    """Calculate intraday Pine VWAP using UTC daily anchors for Binance bars."""

    def __init__(self) -> None:
        self._day = None
        self._price_volume = 0.0
        self._volume = 0.0
        self.value: float | None = None

    def update(self, timestamp_ns: int, high: float, low: float, close: float, volume: float) -> None:
        day = datetime.fromtimestamp(timestamp_ns / 1_000_000_000, tz=UTC).date()
        if day != self._day:
            self._day = day
            self._price_volume = 0.0
            self._volume = 0.0
        self._price_volume += ((high + low + close) / 3.0) * volume
        self._volume += volume
        self.value = self._price_volume / self._volume if self._volume > 0.0 else None

    def reset(self) -> None:
        self._day = None
        self._price_volume = 0.0
        self._volume = 0.0
        self.value = None


class SourceVwma:
    """Calculate volume-weighted moving average over a fixed rolling window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: list[tuple[float, float]] = []
        self.value: float | None = None

    def update(self, close: float, volume: float) -> None:
        self._values.append((close, volume))
        if len(self._values) > self.period:
            self._values.pop(0)
        if len(self._values) == self.period:
            total_volume = sum(item[1] for item in self._values)
            self.value = sum(price * item_volume for price, item_volume in self._values) / total_volume if total_volume else None

    def reset(self) -> None:
        self._values.clear()
        self.value = None


def composite_conditions(
    *,
    close: float,
    vwap: float,
    vwma: float,
    ema_fast: float,
    ema_slow: float,
    rsi: float,
    oversold: float,
    overbought: float,
    macd_signal_ema: float,
    macd_long_ema: float,
    adx: float,
    adx_threshold: float,
    volume: float,
    volume_ema: float,
    trend: int,
) -> tuple[bool, bool]:
    """Return the source buy and sell conjunctions, in that order."""
    active_volume = volume > volume_ema
    active_adx = adx > adx_threshold
    buy = (
        close > vwap
        and close > vwma
        and ema_fast > ema_slow
        and trend == 1
        and rsi > overbought
        and macd_signal_ema > macd_long_ema
        and active_adx
        and active_volume
    )
    sell = (
        close < vwap
        and close < vwma
        and close < ema_slow
        and trend == -1
        and rsi < oversold
        and macd_signal_ema < macd_long_ema
        and active_adx
        and active_volume
    )
    return buy, sell


def edge_signals(
    *,
    buy_condition: bool,
    sell_condition: bool,
    previous_buy_condition: bool,
    previous_sell_condition: bool,
    multiple_signals: bool,
    latched_side: int,
) -> tuple[bool, bool, int]:
    """Return buy, sell, and the updated source latch."""
    updated_latch = 1 if buy_condition else -1 if sell_condition else latched_side
    if multiple_signals:
        return (
            buy_condition and not previous_buy_condition,
            sell_condition and not previous_sell_condition,
            updated_latch,
        )
    return updated_latch == 1 and latched_side != 1, updated_latch == -1 and latched_side != -1, updated_latch


def fixed_exit_hits(
    *,
    side: int,
    entry_price: float,
    high: float,
    low: float,
    stop_loss_percent: float,
    take_profit_percent: float,
) -> tuple[bool, bool]:
    """Return strict source stop-loss and take-profit hits, in that order."""
    if side == 1:
        return (
            low < entry_price * (1.0 - stop_loss_percent / 100.0),
            high > entry_price * (1.0 + take_profit_percent / 100.0),
        )
    if side == -1:
        return (
            high > entry_price * (1.0 + stop_loss_percent / 100.0),
            low < entry_price * (1.0 - take_profit_percent / 100.0),
        )
    return False, False


def _max_multiplier(reverse_limit: int) -> float:
    """Largest source martingale factor: doubling from 1 resets once above reverse_limit."""
    factor = 1.0
    while factor * 2.0 <= reverse_limit:
        factor *= 2.0
    return factor


class MultipleIndicatorQuantitativeTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving representable numeric defaults from FMZ 440105."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 10
    ema_slow_length: PositiveInt = 20
    vwma_length: PositiveInt = 20
    supertrend_period: PositiveInt = 22
    supertrend_multiplier: PositiveFloat = 5.0
    rsi_period: PositiveInt = 14
    oversold: float = 44.0
    overbought: float = 56.0
    macd_long_ema_length: PositiveInt = 26
    macd_signal_ema_length: PositiveInt = 9
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    volume_ema_length: PositiveInt = 10
    multiple_signals: bool = True
    stop_loss_percent: PositiveFloat = 0.5
    take_profit_percent: PositiveFloat = 1.5
    reverse_limit: PositiveInt = 1024
    averaging_position: bool = True
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.000091


class MultipleIndicatorQuantitativeTradingStrategy(Strategy):
    """Trade strict multi-indicator edges with fixed source stop and target rules.

    Managed runtime (Strategy Refactor V3): every opening is sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. The legacy fixed
    1 SOL lot maps to ``order_fraction`` 0.000075065 (1 x median daily close 75.065
    USDT, 2026-05-22..2026-08-19, / (100000 x leverage 10)); the source martingale
    factor (``averaging_position`` false) is passed as a bounded
    ``strategy_size_multiplier`` (at most the largest power of two within
    ``reverse_limit``), and the static invariant ``order_fraction x maximum
    multiplier <= max_total_exposure_fraction`` is validated. Reversals close
    reduce-only first and open from ``on_position_closed`` only when flat with no
    pending orders instead of one netting order. The source percent stop now cancels
    open orders and latches reduce-only closing until flat, with no entry on that
    path. After a restart an open position without logical state is re-adopted with
    its entry at ``avg_px_open``; a net position without a strategy record is closed.
    """

    def __init__(self, config: MultipleIndicatorQuantitativeTradingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_percent < 0.01 or config.take_profit_percent < 0.01:
            raise ValueError("stop_loss_percent and take_profit_percent must be at least 0.01")
        if not config.averaging_position and (
            config.order_fraction * _max_multiplier(config.reverse_limit)
            > config.max_total_exposure_fraction
        ):
            raise ValueError(
                "order_fraction x martingale multiplier exceeds exposure envelope",
            )
        self._exit_pending = False
        self._deferred_entry: tuple[int, float, float] | None = None
        self.instrument: Instrument | None = None
        self.ema_fast = SourceEma(config.ema_fast_length)
        self.ema_slow = SourceEma(config.ema_slow_length)
        self.macd_long_ema = SourceEma(config.macd_long_ema_length)
        self.macd_signal_ema = SourceEma(config.macd_signal_ema_length)
        self.volume_ema = SourceEma(config.volume_ema_length)
        self.rsi = SourceRsi(config.rsi_period)
        self.adx = SourceAdx(config.di_length, config.adx_smoothing)
        self.supertrend = SourceSupertrend(config.supertrend_period, config.supertrend_multiplier)
        self.vwap = SourceVwap()
        self.vwma = SourceVwma(config.vwma_length)
        self._previous_buy_condition = False
        self._previous_sell_condition = False
        self._latched_side = 0
        self._logical_side = 0
        self._entry_price: float | None = None
        self._bars_since_entry = 0
        self._next_quantity = 1.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self.ema_fast.update(close)
        self.ema_slow.update(close)
        self.macd_long_ema.update(close)
        self.macd_signal_ema.update(close)
        self.volume_ema.update(volume)
        self.rsi.update(close)
        self.adx.update(high, low, close)
        self.supertrend.update(high, low, close)
        self.vwap.update(bar.ts_event, high, low, close, volume)
        self.vwma.update(close, volume)

        values = (
            self.vwap.value,
            self.vwma.value,
            self.ema_fast.value,
            self.ema_slow.value,
            self.rsi.value,
            self.macd_signal_ema.value,
            self.macd_long_ema.value,
            self.adx.value,
            self.volume_ema.value,
        )
        if any(value is None for value in values) or not self.supertrend.initialized:
            return
        buy_condition, sell_condition = composite_conditions(
            close=close,
            vwap=float(self.vwap.value),
            vwma=float(self.vwma.value),
            ema_fast=float(self.ema_fast.value),
            ema_slow=float(self.ema_slow.value),
            rsi=float(self.rsi.value),
            oversold=self.config.oversold,
            overbought=self.config.overbought,
            macd_signal_ema=float(self.macd_signal_ema.value),
            macd_long_ema=float(self.macd_long_ema.value),
            adx=float(self.adx.value),
            adx_threshold=self.config.adx_threshold,
            volume=volume,
            volume_ema=float(self.volume_ema.value),
            trend=self.supertrend.trend,
        )
        buy, sell, self._latched_side = edge_signals(
            buy_condition=buy_condition,
            sell_condition=sell_condition,
            previous_buy_condition=self._previous_buy_condition,
            previous_sell_condition=self._previous_sell_condition,
            multiple_signals=self.config.multiple_signals,
            latched_side=self._latched_side,
        )
        self._previous_buy_condition = buy_condition
        self._previous_sell_condition = sell_condition
        if not allow_orders:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        actual = self._actual_side()
        if self._exit_pending:
            self._latch_exit(actual != 0)
            return
        if actual != 0 and self._logical_side == 0 and not self._has_pending():
            if not self._restore_from_position(actual):
                self._latch_exit(True)
                return

        prior_side = self._logical_side
        exited = False
        closing = False
        if prior_side != 0 and self._entry_price is not None:
            self._bars_since_entry += 1
            stop_hit, take_hit = fixed_exit_hits(
                side=self._logical_side,
                entry_price=self._entry_price,
                high=high,
                low=low,
                stop_loss_percent=self.config.stop_loss_percent,
                take_profit_percent=self.config.take_profit_percent,
            )
            opposite_signal = (self._logical_side == 1 and sell) or (self._logical_side == -1 and buy)
            if self._bars_since_entry >= 1 and (stop_hit or take_hit or opposite_signal):
                if stop_hit or opposite_signal:
                    self._next_quantity *= 2.0
                if take_hit or self._next_quantity > self.config.reverse_limit:
                    self._next_quantity = 1.0
                if self.config.averaging_position:
                    self._next_quantity = 1.0
                self._logical_side = 0
                self._entry_price = None
                self._bars_since_entry = 0
                exited = True
                if stop_hit:
                    self._latch_exit(actual != 0)
                    return
                if not opposite_signal:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    closing = True

        target = 1 if buy else -1 if sell else 0
        if exited and target == prior_side:
            target = 0
        if target != 0 and target != self._logical_side:
            self._submit_market_entry(target, close, actual, closing)
            self._logical_side = target
            self._entry_price = close
            self._bars_since_entry = 0

    def _actual_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _restore_from_position(self, actual: int) -> bool:
        """Re-adopt an open position after a restart with its entry at avg_px_open."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._logical_side = actual
        self._entry_price = float(positions[0].avg_px_open)
        self._bars_since_entry = 0
        return True

    def _submit_market_entry(self, target: int, price: float, actual: int, closing: bool) -> None:
        """Open the target side, closing any live position first (never one netting order)."""
        if actual == target and not closing:
            return
        multiplier = float(self._next_quantity)
        if actual != 0:
            self._deferred_entry = (target, price, multiplier)
            if not closing:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(target, price, multiplier)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price, multiplier = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(target, price, multiplier)

    def _open(self, target: int, price: float, multiplier: float) -> None:
        quantity = self._quantity(price, multiplier)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _quantity(self, price: float, multiplier: float = 1.0):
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
                strategy_size_multiplier=multiplier,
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
                     "strategy_size_multiplier": multiplier,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.ema_fast.reset()
        self.ema_slow.reset()
        self.macd_long_ema.reset()
        self.macd_signal_ema.reset()
        self.volume_ema.reset()
        self.rsi.reset()
        self.adx.reset()
        self.supertrend.reset()
        self.vwap.reset()
        self.vwma.reset()
        self._previous_buy_condition = False
        self._previous_sell_condition = False
        self._latched_side = 0
        self._logical_side = 0
        self._entry_price = None
        self._bars_since_entry = 0
        self._next_quantity = 1.0
