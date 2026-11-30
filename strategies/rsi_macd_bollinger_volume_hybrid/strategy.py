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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-bollinger-volume-hybrid"


def population_standard_deviation(values: deque[float]) -> float:
    """Return the population deviation used by Pine's rolling standard deviation."""
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def signal_flags(
    *,
    rsi: float,
    macd_histogram: float,
    close: float,
    upper_band: float,
    lower_band: float,
    volume_spike: bool,
    trend_up: bool,
    trend_down: bool,
    previous_highest: float,
    previous_lowest: float,
    liquidity_high: float,
    liquidity_low: float,
) -> tuple[bool, bool]:
    """Return the source buy and sell signals in that order."""
    buy_signal = (
        (rsi < 30.0 and close < lower_band and close > liquidity_low)
        or (
            macd_histogram > 0.0
            and trend_up
            and close > previous_highest
            and close > liquidity_low
        )
        or (volume_spike and close > upper_band and close > liquidity_low)
    )
    sell_signal = (
        (rsi > 70.0 and close > upper_band and close < liquidity_high)
        or (
            macd_histogram < 0.0
            and trend_down
            and close < previous_lowest
            and close < liquidity_high
        )
        or (volume_spike and close < lower_band and close < liquidity_high)
    )
    return buy_signal, sell_signal


class RsiMacdBollingerVolumeHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    macd_short_period: PositiveInt = 12
    macd_long_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    sma_period: PositiveInt = 20
    bollinger_multiplier: PositiveFloat = 2.0
    volume_spike_multiplier: PositiveFloat = 1.5
    short_term_ma_period: PositiveInt = 50
    long_term_ma_period: PositiveInt = 200
    liquidity_zone_period: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class RsiMacdBollingerVolumeHybridStrategy(Strategy):
    """Trade the source long-only hybrid signals on confirmed hourly bars.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source has no loss
    exit, so V3 adds ``stop_loss_pct`` from the actual average entry price (restart safe);
    a breach, or a position without a strategy record, cancels open orders and latches
    reduce-only closes until actually flat with nothing pending.

    Known source quirk kept unchanged (owner decision): ``signal_flags`` receives the 0-1
    Nautilus RSI value but compares it with 30/70, so the RSI buy leg only needs its band
    conditions and the RSI sell leg never fires.
    """

    def __init__(self, config: RsiMacdBollingerVolumeHybridConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.macd_short_period >= config.macd_long_period:
            raise ValueError("macd_short_period must be less than macd_long_period")
        if config.short_term_ma_period >= config.long_term_ma_period:
            raise ValueError("short_term_ma_period must be less than long_term_ma_period")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._macd_short = ExponentialMovingAverage(int(config.macd_short_period))
        self._macd_long = ExponentialMovingAverage(int(config.macd_long_period))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_period))
        self._basis = SimpleMovingAverage(int(config.sma_period))
        self._volume_average = SimpleMovingAverage(20)
        self._short_term_ma = SimpleMovingAverage(int(config.short_term_ma_period))
        self._long_term_ma = SimpleMovingAverage(int(config.long_term_ma_period))
        self._closes: deque[float] = deque(maxlen=int(config.sma_period))
        self._highs: deque[float] = deque(maxlen=int(config.liquidity_zone_period))
        self._lows: deque[float] = deque(maxlen=int(config.liquidity_zone_period))
        self._breakout_highs: deque[float] = deque(maxlen=10)
        self._breakout_lows: deque[float] = deque(maxlen=10)
        self._macd_histogram = 0.0
        self._exit_pending = False
        self._deferred_entry = None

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

        buy_signal, sell_signal = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if self._has_pending():
            return

        # A source sell closes a long and never opens a short. It takes priority
        # when independently computed buy and sell conditions overlap.
        if sell_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_signal and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        previous_highest = max(self._breakout_highs) if len(self._breakout_highs) == 10 else None
        previous_lowest = min(self._breakout_lows) if len(self._breakout_lows) == 10 else None

        self._rsi.update_raw(close)
        self._macd_short.update_raw(close)
        self._macd_long.update_raw(close)
        if self._macd_short.initialized and self._macd_long.initialized:
            macd_value = float(self._macd_short.value) - float(self._macd_long.value)
            self._macd_signal.update_raw(macd_value)
            if self._macd_signal.initialized:
                self._macd_histogram = macd_value - float(self._macd_signal.value)
        self._basis.update_raw(close)
        self._volume_average.update_raw(volume)
        self._short_term_ma.update_raw(close)
        self._long_term_ma.update_raw(close)

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        self._breakout_highs.append(high)
        self._breakout_lows.append(low)

        ready = (
            self._rsi.initialized
            and self._macd_signal.initialized
            and self._basis.initialized
            and self._volume_average.initialized
            and self._short_term_ma.initialized
            and self._long_term_ma.initialized
            and len(self._closes) == int(self.config.sma_period)
            and len(self._highs) == int(self.config.liquidity_zone_period)
            and previous_highest is not None
            and previous_lowest is not None
        )
        if not ready:
            return False, False

        deviation = population_standard_deviation(self._closes)
        basis = float(self._basis.value)
        band_offset = float(self.config.bollinger_multiplier) * deviation
        volume_spike = volume > float(self._volume_average.value) * float(self.config.volume_spike_multiplier)
        return signal_flags(
            rsi=float(self._rsi.value),
            macd_histogram=self._macd_histogram,
            close=close,
            upper_band=basis + band_offset,
            lower_band=basis - band_offset,
            volume_spike=volume_spike,
            trend_up=float(self._short_term_ma.value) > float(self._long_term_ma.value),
            trend_down=float(self._short_term_ma.value) < float(self._long_term_ma.value),
            previous_highest=previous_highest,
            previous_lowest=previous_lowest,
            liquidity_high=max(self._highs),
            liquidity_low=min(self._lows),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit: ``stop_loss_pct`` from the actual average entry price (restart safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _entry_price(self) -> float | None:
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

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._macd_short.reset()
        self._macd_long.reset()
        self._macd_signal.reset()
        self._basis.reset()
        self._volume_average.reset()
        self._short_term_ma.reset()
        self._long_term_ma.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._breakout_highs.clear()
        self._breakout_lows.clear()
        self._macd_histogram = 0.0
        self._exit_pending = False
