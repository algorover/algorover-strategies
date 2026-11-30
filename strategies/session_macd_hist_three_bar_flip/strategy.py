from __future__ import annotations

from collections import deque
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "session-macd-hist-three-bar-flip"


class SessionMacdHistThreeBarFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    entry_session: str = "0900-0915"
    take_profit_pct: PositiveFloat = 0.03
    stop_loss_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SessionMacdHistThreeBarFlip(Strategy):
    """Session-gated three-bar MACD histogram zero-cross flips with bracket exits.

    FMZ index 4714 — 时空优化多时间框架MACD策略Time-and-Space-Optimized-Multi-Timeframe-MACD-Strategy.md.
    Executable Pine: three consecutive bullish/bearish candles, ``crossover(hist,0)``
    / ``crossunder(hist,0)`` during ``0900-0915`` session, EMA MACD 12/26/9, and
    ``strategy.exit`` brackets. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Narrative 21:00-21:15 flat is not in executable Pine (``exit`` var unused).

    Changelog:
    - 2026-08-19: Forex tick ``tp``/``sl`` inputs converted to ``_pct`` for crypto.
    - 2026-08-19: Bracket exits run before pending-order gate so TP/SL still fire.
    - 2026-09-26: Strategy Refactor V3. Opening orders go only through the shared managed
      capital-fraction decision with the Runtime exposure snapshot. An opposite signal
      closes reduce-only first and defers the new entry until ``on_position_closed``
      proves the account flat with no pending orders. A bracket hit cancels open orders
      and latches reduce-only closes until flat with nothing pending. After a restart the
      bracket is rebuilt from the actual average entry price (or the position is closed
      when there is no strategy position record).
    """

    _BAR_DURATION = timedelta(hours=1)

    def __init__(self, config: SessionMacdHistThreeBarFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._entry_start, self._entry_end = self._parse_session(config.entry_session)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._signal = ExponentialMovingAverage(int(config.signal_length))
        self._candles: deque[tuple[float, float]] = deque(maxlen=3)
        self._prev_hist: float | None = None
        self._entry_price: float | None = None
        self._bracket_side: OrderSide | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            in_position = is_long = is_short = False
        if in_position and self._entry_price is None:
            if not self._rebuild_bracket(is_long):
                self._latch_exit(True)
                return
        if self._check_bracket(bar, in_position):
            return
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and self.config.allow_long and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and self.config.allow_short and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._entry_price = None
            self._bracket_side = None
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

    def _rebuild_bracket(self, is_long: bool) -> bool:
        """Restart recovery: re-arm the bracket from the actual average entry price."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._entry_price = float(positions[0].avg_px_open)
        self._bracket_side = OrderSide.BUY if is_long else OrderSide.SELL
        return True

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._candles.append((open_px, close))
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            return None
        hist = macd - float(self._signal.value)
        prev_hist = self._prev_hist
        self._prev_hist = hist
        if prev_hist is None or len(self._candles) < 3:
            return None
        bullish = all(c > o for o, c in self._candles)
        bearish = all(c < o for o, c in self._candles)
        hist_up = prev_hist <= 0.0 and hist > 0.0
        hist_down = prev_hist >= 0.0 and hist < 0.0
        if not trade or not self._in_entry_session(bar):
            return None
        return bullish and hist_up, bearish and hist_down

    def _check_bracket(self, bar: Bar, in_position: bool) -> bool:
        if self._entry_price is None or self._bracket_side is None:
            return False
        if not in_position:
            # Stale bracket without a position (e.g. closed elsewhere): disarm it.
            self._entry_price = None
            self._bracket_side = None
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        entry = self._entry_price
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        hit = False
        if self._bracket_side == OrderSide.BUY:
            if high >= entry * (1.0 + tp) or low <= entry * (1.0 - sl):
                hit = True
        elif low <= entry * (1.0 - tp) or high >= entry * (1.0 + sl):
            hit = True
        if hit:
            self._entry_price = None
            self._bracket_side = None
            self._latch_exit(True)
        return hit

    def _in_entry_session(self, bar: Bar) -> bool:
        close_time = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC)
        open_time = close_time - self._BAR_DURATION
        minute = open_time.hour * 60 + open_time.minute
        return self._entry_start <= minute < self._entry_end

    @staticmethod
    def _parse_session(value: str) -> tuple[int, int]:
        start_text, end_text = value.split("-", maxsplit=1)
        start = int(start_text[:2]) * 60 + int(start_text[2:])
        end = int(end_text[:2]) * 60 + int(end_text[2:])
        return start, end

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._entry_price = price
        self._bracket_side = side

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
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self._candles.clear()
        self._prev_hist = None
        self._entry_price = None
        self._bracket_side = None
        self._exit_pending = False
        self._deferred_entry = None
