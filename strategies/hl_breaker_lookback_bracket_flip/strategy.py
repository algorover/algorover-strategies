from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hl-breaker-lookback-bracket-flip"


def _index_of_extreme(values: list[float], *, highest: bool) -> int:
    index = 0
    current = values[0]
    for i in range(1, len(values)):
        if highest:
            if values[i] >= current:
                index = i
                current = values[i]
        elif values[i] <= current:
            index = i
            current = values[i]
    return index


@dataclass(frozen=True)
class _BreakerSignals:
    enter_long: bool
    enter_short: bool


class HlBreakerLookbackBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    candles_back: PositiveInt = 50
    min_bars_since_extreme: PositiveInt = 30
    use_high_low: bool = True
    take_profit_pct_long: PositiveFloat = 0.001
    stop_loss_pct_long: PositiveFloat = 0.0015
    take_profit_pct_short: PositiveFloat = 0.001
    stop_loss_pct_short: PositiveFloat = 0.0015
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HlBreakerLookbackBracketFlip(Strategy):
    """Rolling high/low breaker with percent brackets.

    FMZ index 5696 (高低突破回测策略). Pine tracks rolling extrema with
    ``barsSinceLastHigh/Low`` and enters on ``isNewHigh`` / ``isNewLow`` when the
    prior extreme is older than ``lastBarsBackMinimum``. Brackets use entry-average
    percentage stop/limit (Pine inputs 0.1/0.15 divided by 100 → 0.001/0.0015).
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. Review 2026-08-21: fixed
    bracket pct scale (was 10%/15%, Pine is 0.1%/0.15%).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. Bracket levels are rebuilt every
    bar from the actual average entry price of the cached position (restart-safe);
    a breach cancels open orders and closes reduce-only through a persistent latch
    until actually flat with nothing pending, with no entry on that path. An opposite
    breakout closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill brackets,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: HlBreakerLookbackBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct_long", "stop_loss_pct_short"):
            if not 0.0001 <= getattr(config, name) < 1.0:
                raise ValueError(f"{name} must be in [0.0001, 1)")
        for name in ("take_profit_pct_long", "take_profit_pct_short"):
            if not 0.0 < getattr(config, name) < 1.0:
                raise ValueError(f"{name} must be in (0, 1)")
        lookback = int(config.candles_back)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lookback + 1)
        self._lows: deque[float] = deque(maxlen=lookback + 1)
        self._closes: deque[float] = deque(maxlen=lookback + 1)
        self._prev_max = 0.0
        self._prev_min = 0.0
        self._prev_bars_since_high = 0
        self._prev_bars_since_low = 0
        self._max = 0.0
        self._min = 0.0
        self._bars_since_high = 0
        self._bars_since_low = 0
        self._initialized = False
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
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), close, is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        if signals.enter_long and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif signals.enter_short and not is_short:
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

    def _bracket_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        """Percent stop/target from the actual average fill; restart-safe (read from cache)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        c = self.config
        if is_long:
            stop = entry * (1.0 - float(c.stop_loss_pct_long))
            target = entry * (1.0 + float(c.take_profit_pct_long))
            return low <= stop or close <= stop or high >= target
        stop = entry * (1.0 + float(c.stop_loss_pct_short))
        target = entry * (1.0 - float(c.take_profit_pct_short))
        return high >= stop or close >= stop or low <= target

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> _BreakerSignals | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.appendleft(high)
        self._lows.appendleft(low)
        self._closes.appendleft(close)
        lookback = int(self.config.candles_back)
        if len(self._highs) < lookback + 1:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        closes = list(self._closes)
        high_series = highs if self.config.use_high_low else closes
        low_series = lows if self.config.use_high_low else closes
        idx_high = _index_of_extreme(high_series[: lookback + 1], highest=True)
        idx_low = _index_of_extreme(low_series[: lookback + 1], highest=False)
        max_level = high_series[idx_high]
        min_level = low_series[idx_low]
        bars_since_high = idx_high
        bars_since_low = idx_low

        if not self._initialized:
            self._prev_max = max_level
            self._prev_min = min_level
            self._prev_bars_since_high = bars_since_high
            self._prev_bars_since_low = bars_since_low
            self._max = max_level
            self._min = min_level
            self._bars_since_high = bars_since_high
            self._bars_since_low = bars_since_low
            self._initialized = True
            return None

        min_gap = int(self.config.min_bars_since_extreme)
        if self.config.use_high_low:
            is_new_high = high > self._prev_max and self._prev_bars_since_high + 1 > min_gap
            is_new_low = low < self._prev_min and self._prev_bars_since_low + 1 > min_gap
        else:
            is_new_high = close > self._prev_max and self._prev_bars_since_high + 1 > min_gap
            is_new_low = close < self._prev_min and self._prev_bars_since_low + 1 > min_gap

        self._prev_max = self._max
        self._prev_min = self._min
        self._prev_bars_since_high = self._bars_since_high
        self._prev_bars_since_low = self._bars_since_low

        self._max = max_level
        self._min = min_level
        self._bars_since_high = bars_since_high
        self._bars_since_low = bars_since_low
        if high > self._max:
            self._max = high
            self._bars_since_high = 0
        if low < self._min:
            self._min = low
            self._bars_since_low = 0

        if not trade:
            return None
        return _BreakerSignals(enter_long=is_new_high, enter_short=is_new_low)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._initialized = False
        self._exit_pending = False
        self._deferred_entry = None
