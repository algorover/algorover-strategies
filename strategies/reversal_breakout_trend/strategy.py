from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "reversal-breakout-trend"


class _FortyFiveMinuteAggregator:
    """Aggregate three UTC-aligned 15-minute bars into one 45-minute bar."""

    _interval_ns = 45 * 60 * 1_000_000_000

    def __init__(self) -> None:
        self._bucket: int | None = None
        self._bars: list[tuple[float, float, float, int]] = []

    def update(self, bar: Bar) -> tuple[float, float, float] | None:
        ts_event = int(bar.ts_event)
        bucket = (max(ts_event, 1) - 1) // self._interval_ns
        if self._bucket != bucket:
            self._bucket = bucket
            self._bars.clear()
        self._bars.append(
            (
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
                ts_event,
            )
        )
        if ts_event % self._interval_ns != 0 or len(self._bars) != 3:
            return None
        high = max(item[0] for item in self._bars)
        low = min(item[1] for item in self._bars)
        close = self._bars[-1][2]
        self._bars.clear()
        return high, low, close

    def reset(self) -> None:
        self._bucket = None
        self._bars.clear()


class _SignalModel:
    """Evaluate the stateful Pine signals from completed OHLC bars."""

    def __init__(
        self,
        length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        lookback: int,
        trade_reverse: bool,
    ) -> None:
        self.length = length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.level = level
        self.lookback = lookback
        self.trade_reverse = trade_reverse
        self._highs: deque[float] = deque(maxlen=max(length, lookback))
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=2)
        self._raw_stoch: deque[float] = deque(maxlen=k_smoothing)
        self._fast_values: deque[float] = deque(maxlen=d_length)
        self._reversal_position = 0

    def update(self, high: float, low: float, close: float) -> int:
        breakout = int(
            len(self._highs) >= self.lookback
            and high > max(list(self._highs)[-self.lookback :])
        )
        self._highs.append(high)
        self._lows.append(low)

        fast: float | None = None
        slow: float | None = None
        if len(self._highs) >= self.length and len(self._lows) >= self.length:
            length_highs = list(self._highs)[-self.length :]
            highest = max(length_highs)
            lowest = min(self._lows)
            raw = 0.0 if highest <= lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stoch.append(raw)
            if len(self._raw_stoch) == self.k_smoothing:
                fast = sum(self._raw_stoch) / self.k_smoothing
                self._fast_values.append(fast)
                if len(self._fast_values) == self.d_length:
                    slow = sum(self._fast_values) / self.d_length

        if fast is not None and slow is not None and len(self._closes) == 2:
            two_bars_ago, previous = self._closes
            if two_bars_ago < previous and close > previous and fast < slow and fast > self.level:
                self._reversal_position = 1
            elif two_bars_ago > previous and close < previous and fast > slow and fast < self.level:
                self._reversal_position = -1
        self._closes.append(close)

        signal = 1 if self._reversal_position == 1 and breakout == 1 else 0
        if self.trade_reverse and signal == 1:
            return -1
        return signal

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch.clear()
        self._fast_values.clear()
        self._reversal_position = 0


class ReversalBreakoutTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    lookback: PositiveInt = 4
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ReversalBreakoutTrend(Strategy):
    """Combine a persistent 123 reversal state with a one-bar high breakout.

    FMZ strategy 428626 runs on completed 45-minute bars. The breakout leg only
    emits long signals, so the default configuration enters long or becomes flat.
    Enabling the source's reverse option maps those long signals to short entries.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. Openings are sized by the shared
      capital-fraction decision against the Runtime exposure snapshot (legacy
      ``notional_fraction`` 0.3 = ``leverage`` x ``order_fraction``). The source has
      no loss exit, so a ``stop_loss_pct`` stop from the actual average entry price is
      checked on every completed 15-minute feed bar; a breach cancels open orders and
      closes reduce-only through a persistent latch until flat with nothing pending.
      Flips close first and open only after ``on_position_closed`` proves the account
      flat. The 45-minute aggregator now advances even while an order is pending.
    """

    def __init__(self, config: ReversalBreakoutTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._aggregator = _FortyFiveMinuteAggregator()
        self._signals = _SignalModel(
            length=int(config.length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            lookback=int(config.lookback),
            trade_reverse=config.trade_reverse,
        )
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
            self._advance_feed(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        completed = self._advance_feed(bar)
        signal = None if completed is None else completed[0]
        # The stop is checked on every completed 15-minute feed bar; the source signal
        # only acts on completed 45-minute bars.
        self._apply_direction(
            signal, bar.high.as_double(), bar.low.as_double(), bar.close.as_double(),
        )

    def _advance_feed(self, bar: Bar) -> tuple[int, float] | None:
        completed = self._aggregator.update(bar)
        if completed is None:
            return None
        high, low, close = completed
        return self._signals.update(high=high, low=low, close=close), close

    # --- Strategy Refactor V3 managed execution ---------------------------------------

    def _apply_direction(
        self, desired: int | None, high: float, low: float, close: float,
    ) -> None:
        """Run the loss exit and latch, then converge on ``desired``.

        ``desired`` is 1 (long), -1 (short), 0 (flat) or ``None`` (hold). Flips close
        reduce-only first and defer the new entry until ``on_position_closed`` proves the
        account flat with nothing pending; the new side is never sized while the old one
        is open.
        """
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if desired is None or self._has_pending():
            return
        if desired == 0:
            if is_long or is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            return
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        if is_long or is_short:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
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

        Returns True while the exit is still in progress; no entry happens on this path.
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
        """Percent loss exit from the actual average fill; restart-safe (read from cache)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._aggregator.reset()
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
