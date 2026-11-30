from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isclose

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


STRATEGY_SLUG = "kifiers-hidden-mfi-stoch"


class RollingEma:
    """Calculate an EMA seeded with the first complete simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        multiplier = 2.0 / (self.period + 1.0)
        self.value += (value - self.value) * multiplier

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class WilderAtr:
    """Calculate Pine-style ATR with Wilder smoothing."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = (self.value * (self.period - 1) + true_range) / self.period

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class MoneyFlowIndex:
    """Calculate MFI using the source script's close input and bar volume."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._positive: deque[float] = deque(maxlen=period)
        self._negative: deque[float] = deque(maxlen=period)
        self._previous_source: float | None = None

    def update(self, source: float, volume: float) -> None:
        raw_flow = source * volume
        positive = raw_flow if self._previous_source is not None and source > self._previous_source else 0.0
        negative = raw_flow if self._previous_source is not None and source < self._previous_source else 0.0
        self._positive.append(positive)
        self._negative.append(negative)
        self._previous_source = source
        if len(self._positive) < self.period:
            self.value = None
            return
        positive_sum = sum(self._positive)
        negative_sum = sum(self._negative)
        if negative_sum == 0.0:
            self.value = 100.0 if positive_sum > 0.0 else 50.0
            return
        self.value = 100.0 - 100.0 / (1.0 + positive_sum / negative_sum)

    def reset(self) -> None:
        self.value = None
        self._positive.clear()
        self._negative.clear()
        self._previous_source = None


def confirmed_pivot(values: deque[float], left: int, right: int, *, high: bool) -> float | None:
    """Return the confirmed center pivot or None for an incomplete/non-pivot window."""
    required = left + right + 1
    if len(values) < required:
        return None
    window = list(values)[-required:]
    center = window[left]
    extreme = max(window) if high else min(window)
    return center if center == extreme else None


@dataclass(frozen=True)
class SourceSignal:
    """Describe the confirmed-bar entry decision and its captured support."""

    enter_long: bool
    trend_entry: bool
    divergence_entry: bool
    support_price: float | None


def exit_reason(
    *,
    high: float,
    close: float,
    entry_price: float,
    support_price: float | None,
    take_profit_pct: float,
) -> str | None:
    """Return the source exit reason, giving the active profit limit priority."""
    target_price = entry_price * (1.0 + take_profit_pct / 100.0)
    if high >= target_price or isclose(high, target_price, rel_tol=1e-12, abs_tol=1e-12):
        return "take_profit"
    if support_price is not None and close <= support_price:
        return "stop_loss"
    return None


class KifiersSignalEngine:
    """Evaluate the source indicators and entry rules on confirmed bars."""

    def __init__(
        self,
        *,
        vwma_length: int,
        sma_length: int,
        stoch_length: int,
        mfi_length: int,
        obv_length: int,
        atr_trend_length: int,
        price_pivot_length: int,
        price_inaccuracy: float,
        divergence_valid_period: int,
        mfi_left: int,
        mfi_right: int,
        support_inaccuracy: float,
        enable_trend_entry: bool,
        enable_divergence_entry: bool,
    ) -> None:
        self.vwma_length = vwma_length
        self.sma_length = sma_length
        self.stoch_length = stoch_length
        self.obv_length = obv_length
        self.atr_trend_length = atr_trend_length
        self.price_pivot_length = price_pivot_length
        self.price_inaccuracy = price_inaccuracy
        self.divergence_valid_period = divergence_valid_period
        self.mfi_left = mfi_left
        self.mfi_right = mfi_right
        self.support_inaccuracy = support_inaccuracy
        self.enable_trend_entry = enable_trend_entry
        self.enable_divergence_entry = enable_divergence_entry
        history_size = max(
            vwma_length,
            sma_length,
            stoch_length,
            price_pivot_length * 2 + 1,
        )
        self._highs: deque[float] = deque(maxlen=history_size)
        self._lows: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._volumes: deque[float] = deque(maxlen=history_size)
        self._mfi_values: deque[float] = deque(maxlen=mfi_left + mfi_right + 1)
        self._atr = WilderAtr(14)
        self._atr_fast = RollingEma(max(1, atr_trend_length // 2))
        self._atr_slow = RollingEma(atr_trend_length)
        self._obv_ema = RollingEma(obv_length)
        self._mfi = MoneyFlowIndex(mfi_length)
        self._previous_close: float | None = None
        self._previous_mfi: float | None = None
        self._obv = 0.0
        self._support_price: float | None = None
        self._price_pivot_low = 0.0
        self._mfi_pivot_low = 0.0
        self._buy_until_bar = 0
        self._bar_index = -1

    def update(self, *, high: float, low: float, close: float, volume: float, is_flat: bool) -> SourceSignal:
        self._bar_index += 1
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._volumes.append(volume)

        if self._previous_close is not None:
            if close > self._previous_close:
                self._obv += volume
            elif close < self._previous_close:
                self._obv -= volume
        self._obv_ema.update(self._obv)
        self._atr.update(high, low, close)
        if self._atr.value is not None and close != 0.0:
            normalized_atr = self._atr.value / close
            self._atr_fast.update(normalized_atr)
            self._atr_slow.update(normalized_atr)
        self._mfi.update(close, volume)

        price_high_pivot = confirmed_pivot(
            self._highs,
            self.price_pivot_length,
            self.price_pivot_length,
            high=True,
        )
        price_low_pivot = confirmed_pivot(
            self._lows,
            self.price_pivot_length,
            self.price_pivot_length,
            high=False,
        )
        support_pivot = confirmed_pivot(self._lows, 20, 20, high=False)
        previous_support = self._support_price
        if support_pivot is not None:
            self._support_price = low
        if previous_support is not None and low * (1.0 + self.support_inaccuracy) < previous_support:
            self._support_price = low

        previous_price_pivot_low = self._price_pivot_low
        has_price_pivot = price_high_pivot is not None or price_low_pivot is not None
        if low * (1.0 + self.price_inaccuracy) < previous_price_pivot_low or (
            price_low_pivot is not None
            and low * (1.0 - self.price_inaccuracy) > previous_price_pivot_low
        ):
            self._price_pivot_low = low
        higher_price_low = has_price_pivot and self._price_pivot_low > previous_price_pivot_low

        mfi_pivot_low: float | None = None
        if self._mfi.value is not None:
            self._mfi_values.append(self._mfi.value)
            mfi_pivot_low = confirmed_pivot(
                self._mfi_values,
                self.mfi_left,
                self.mfi_right,
                high=False,
            )
        previous_mfi_pivot_low = self._mfi_pivot_low
        if mfi_pivot_low is not None:
            self._mfi_pivot_low = mfi_pivot_low
        higher_mfi_low = mfi_pivot_low is not None and self._mfi_pivot_low > previous_mfi_pivot_low

        stoch = self._stoch()
        vwma = self._vwma()
        sma = self._sma()
        ranging = (
            self._atr_fast.value is not None
            and self._atr_slow.value is not None
            and self._atr_fast.value < self._atr_slow.value
        )
        crossing_over = vwma is not None and sma is not None and vwma > sma and close >= vwma
        long_trend = (
            self._obv_ema.value is not None
            and self._obv > self._obv_ema.value
            and not ranging
        )
        mfi_crossed_above = (
            self._mfi.value is not None
            and self._previous_mfi is not None
            and self._mfi.value > 50.0
            and self._previous_mfi <= 50.0
        )
        trend_entry = bool(
            self.enable_trend_entry
            and stoch is not None
            and stoch >= 50.0
            and mfi_crossed_above
            and crossing_over
            and long_trend
            and not ranging
        )
        divergence_signal = bool(
            self.enable_divergence_entry
            and higher_price_low
            and higher_mfi_low
            and crossing_over
            and stoch is not None
            and stoch >= 50.0
            and ranging
        )
        if divergence_signal:
            # The source hard-codes five bars and does not use its declared period input.
            self._buy_until_bar = self._bar_index + 5
        divergence_entry = self._bar_index <= self._buy_until_bar and is_flat

        self._previous_close = close
        self._previous_mfi = self._mfi.value
        return SourceSignal(
            enter_long=trend_entry or divergence_entry,
            trend_entry=trend_entry,
            divergence_entry=divergence_entry,
            support_price=self._support_price,
        )

    def _sma(self) -> float | None:
        if len(self._closes) < self.sma_length:
            return None
        values = list(self._closes)[-self.sma_length :]
        return sum(values) / self.sma_length

    def _vwma(self) -> float | None:
        if len(self._closes) < self.vwma_length:
            return None
        closes = list(self._closes)[-self.vwma_length :]
        volumes = list(self._volumes)[-self.vwma_length :]
        volume_sum = sum(volumes)
        if volume_sum == 0.0:
            return None
        return sum(price * volume for price, volume in zip(closes, volumes)) / volume_sum

    def _stoch(self) -> float | None:
        if len(self._closes) < self.stoch_length:
            return None
        highest = max(list(self._highs)[-self.stoch_length :])
        lowest = min(list(self._lows)[-self.stoch_length :])
        spread = highest - lowest
        return 0.0 if spread == 0.0 else 100.0 * (self._closes[-1] - lowest) / spread


class KifiersHiddenMfiStochConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the executable defaults from FMZ 435885."""

    instrument_id: InstrumentId
    bar_type: BarType
    vwma_length: PositiveInt = 50
    sma_length: PositiveInt = 50
    stoch_length: PositiveInt = 28
    mfi_length: PositiveInt = 7
    obv_length: PositiveInt = 100
    atr_trend_length: PositiveInt = 100
    price_pivot_length: PositiveInt = 5
    price_inaccuracy: PositiveFloat = 0.05
    divergence_valid_period: PositiveInt = 3
    mfi_left: PositiveInt = 5
    mfi_right: PositiveInt = 2
    take_profit_pct: PositiveFloat = 10.0
    support_inaccuracy: PositiveFloat = 0.03
    stop_loss_pct: PositiveFloat = 8.0
    enable_trend_entry: bool = True
    enable_divergence_entry: bool = True
    warmup_days: PositiveInt = 14
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class KifiersHiddenMfiStochStrategy(Strategy):
    """Trade the source long-only MFI/STOCH trend and divergence signals.

    Strategy Refactor V3: the source 95% equity allocation maps to ``order_fraction``
    0.95 at venue leverage 1 and every opening goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (no account balance
    reads). The source support stop can be absent, so an added ``stop_loss_pct`` closes
    when a completed bar low breaches that distance below the actual average entry (so it
    also covers a restart); a position without a strategy position record is closed.
    Every exit latches: cancel open orders and keep closing reduce-only until flat with
    nothing pending, with no entry on that path.
    """

    def __init__(self, config: KifiersHiddenMfiStochConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._support_price: float | None = None
        self._engine = self._new_signal_engine()

    def _new_signal_engine(self) -> KifiersSignalEngine:
        """Return a fresh signal engine configured from the strategy inputs."""
        return KifiersSignalEngine(
            vwma_length=self.config.vwma_length,
            sma_length=self.config.sma_length,
            stoch_length=self.config.stoch_length,
            mfi_length=self.config.mfi_length,
            obv_length=self.config.obv_length,
            atr_trend_length=self.config.atr_trend_length,
            price_pivot_length=self.config.price_pivot_length,
            price_inaccuracy=self.config.price_inaccuracy,
            divergence_valid_period=self.config.divergence_valid_period,
            mfi_left=self.config.mfi_left,
            mfi_right=self.config.mfi_right,
            support_inaccuracy=self.config.support_inaccuracy,
            enable_trend_entry=self.config.enable_trend_entry,
            enable_divergence_entry=self.config.enable_divergence_entry,
        )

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        signal = self._engine.update(
            high=high,
            low=low,
            close=close,
            volume=bar.volume.as_double(),
            is_flat=not is_long,
        )
        if signal.enter_long:
            self._support_price = signal.support_price
        if not allow_orders:
            return
        in_position = not self.portfolio.is_flat(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
        elif in_position:
            entry_price = self._average_entry_price()
            if entry_price is None or entry_price <= 0.0 or not is_long:
                # No strategy position record (or a foreign short): exit rather than hold.
                self._latch_exit(True)
                return
            stop_hit = low * 100.0 <= entry_price * (100.0 - float(self.config.stop_loss_pct))
            if stop_hit or exit_reason(
                high=high,
                close=close,
                entry_price=entry_price,
                support_price=self._support_price,
                take_profit_pct=self.config.take_profit_pct,
            ) is not None:
                self._latch_exit(True)
            return
        if signal.enter_long and not self._has_pending():
            self._submit_long(close)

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

    def _average_entry_price(self) -> float | None:
        """Return the quantity-weighted open price for this strategy's positions."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        total_quantity = sum(position.quantity.as_double() for position in positions)
        if total_quantity == 0.0:
            return None
        total_cost = sum(
            float(position.avg_px_open) * position.quantity.as_double()
            for position in positions
        )
        return total_cost / total_quantity

    def _submit_long(self, close: float) -> None:
        """Submit a long market order sized by the shared managed capital fraction."""
        assert self.instrument is not None
        quantity = self._qty(close)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._support_price = None
        self._engine = self._new_signal_engine()
        self._exit_pending = False
