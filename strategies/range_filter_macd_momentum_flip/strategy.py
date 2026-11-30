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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self.seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) < self.period:
                return None
            self.value = sum(self.seed) / self.period
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class RangeFilter:
    def __init__(self, period: int, multiplier: float) -> None:
        self.first_ema = PineEma(period)
        self.second_ema = PineEma(period * 2 - 1)
        self.multiplier = multiplier
        self.previous_source: float | None = None
        self.filtered: float | None = None
        self.upward = 0
        self.downward = 0

    def update(self, source: float) -> tuple[float, int, int] | None:
        change = None if self.previous_source is None else abs(source - self.previous_source)
        self.previous_source = source
        average_range = self.first_ema.update(change if change is not None else 0.0)
        smooth_range = self.second_ema.update(average_range) if average_range is not None else None
        if smooth_range is None:
            return None
        smooth_range *= self.multiplier
        previous_filter = self.filtered if self.filtered is not None else source
        if source > previous_filter:
            filtered = previous_filter if source - smooth_range < previous_filter else source - smooth_range
        else:
            filtered = previous_filter if source + smooth_range > previous_filter else source + smooth_range
        if filtered > previous_filter:
            self.upward += 1
            self.downward = 0
        elif filtered < previous_filter:
            self.upward = 0
            self.downward += 1
        self.filtered = filtered
        return filtered, self.upward, self.downward


class _WilderRma:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            self._seed.clear()
            return self.value
        self.value = (src + (self._length - 1) * self.value) / self._length
        return self.value


STRATEGY_SLUG = "range-filter-macd-momentum-flip"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class RangeFilterMacdMomentumFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sampling_period: PositiveInt = 100
    range_multiplier: PositiveFloat = 3.0
    sensitivity: PositiveFloat = 150.0
    fast_ema_length: PositiveInt = 20
    slow_ema_length: PositiveInt = 40
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    dead_zone_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class RangeFilterMacdMomentumFlip(Strategy):
    """Range-filter reversal flip gated by MACD delta vs Bollinger width.

    FMZ index 5392 (Range-Breakthrough-Dual-Moving-Average-Filtering-Strategy.md).
    Range-filter direction flip plus ``trendUp > e1`` / ``trendDown > e1`` momentum
    filter from MACD delta and BB channel width. Percent TP/SL disabled in Pine
    (``SS=false``). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    ``notional_fraction`` balance allocation). An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending; it is restart-safe because it reads
    ``avg_px_open`` from the cache.
    """

    def __init__(self, config: RangeFilterMacdMomentumFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._range = RangeFilter(int(config.sampling_period), float(config.range_multiplier))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._dead_zone = _WilderRma(int(config.dead_zone_length))
        self._prev_close: float | None = None
        self._prev_macd: float | None = None
        self._condition_state = 0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True) or (False, False)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _bb_width(self) -> float | None:
        if len(self._closes) < int(self.config.bb_length) or not self._bb_basis.initialized:
            return None
        mean = float(self._bb_basis.value)
        variance = sum((x - mean) ** 2 for x in self._closes) / len(self._closes)
        stdev = variance**0.5
        return 2.0 * float(self.config.bb_mult) * stdev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_source = self._prev_close
        self._prev_close = close
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._closes.append(close)
        self._bb_basis.update_raw(close)
        tr = max(high - low, abs(high - close), abs(low - close))
        self._dead_zone.update(tr)
        rf = self._range.update(close)
        if not self._fast.initialized or not self._slow.initialized or rf is None:
            return None
        macd = float(self._fast.value) - float(self._slow.value)
        prev_macd = self._prev_macd
        self._prev_macd = macd
        bb_width = self._bb_width()
        if prev_source is None or prev_macd is None or bb_width is None:
            return None
        filtered, upward, downward = rf
        long_raw = (
            (close > filtered and close > prev_source and upward > 0)
            or (close > filtered and close < prev_source and upward > 0)
        )
        short_raw = (
            (close < filtered and close < prev_source and downward > 0)
            or (close < filtered and close > prev_source and downward > 0)
        )
        prev_state = self._condition_state
        if long_raw:
            self._condition_state = 1
        elif short_raw:
            self._condition_state = -1
        long_condition = long_raw and prev_state == -1
        short_condition = short_raw and prev_state == 1
        if not trade:
            return None
        t1 = (macd - prev_macd) * float(self.config.sensitivity)
        trend_up = t1 if t1 >= 0.0 else 0.0
        trend_down = -t1 if t1 < 0.0 else 0.0
        long_sig = long_condition and trend_up > bb_width and trend_up > 0.0
        short_sig = short_condition and trend_down > bb_width and trend_down > 0.0
        return long_sig, short_sig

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
        self._exit_pending = False
        self._deferred_entry = None
        self._range = RangeFilter(int(self.config.sampling_period), float(self.config.range_multiplier))
        self._fast.reset()
        self._slow.reset()
        self._bb_basis.reset()
        self._closes.clear()
        self._dead_zone = _WilderRma(int(self.config.dead_zone_length))
        self._prev_close = None
        self._prev_macd = None
        self._condition_state = 0
