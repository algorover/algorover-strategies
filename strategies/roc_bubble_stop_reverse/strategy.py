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
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "roc-bubble-stop-reverse"


class RocBubbleStopReverseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    roc_length: PositiveInt = 365
    bubble_threshold: float = 200.0
    stop_loss_pct: PositiveFloat = 10.0
    bubble_lookback_bars: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 400


class RocBubbleStopReverse(Strategy):
    """ROC crossover with bubble short and stop-loss reverse flips.

    FMZ index 3189 (Rate-of-Change-Quantitative-Strategy.md). Long when
    ``crossover(roc, 0)[1]`` and ``roc > 0``; short on ``crossunder(roc, 0)[1]``
    with ``roc < 0`` or bubble exit (ROC above threshold for seven bars then
    crosses under bubble level while ``inBubble``). Percent stop on bar
    high/low; when stopped flat, reverse to the opposite side. Fixed-ratio
    sizing replaced by managed ``order_fraction``. Chart ``period: 1d``.

    Changelog 2026-08-13: latch ``shortBubbleCondition`` once seven prior ROC
    bars exceed threshold; evaluate long/short entries as independent ``if``
    blocks (short may follow long same bar).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. The percent stop
    cancels open orders and latches reduce-only closes until actually flat with nothing
    pending; the source stop-and-reverse entry is taken only after that, once flat. After
    a restart the stop is rebuilt from the actual average entry; a net position without a
    strategy position record is closed (without a reverse).
    """

    def __init__(self, config: RocBubbleStopReverseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.roc_length) + 5)
        self._roc_history: deque[float] = deque(maxlen=int(config.bubble_lookback_bars) + 3)
        self._prev_roc: float | None = None
        self._prev_prev_roc: float | None = None
        self._in_bubble = False
        self._short_bubble_condition = False
        self._entry_side: str | None = None
        self._stop_price = 0.0
        self._reverse_on_flat = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, str] | None = None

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
            roc = self._compute_roc(data.close.as_double())
            if roc is not None:
                self._commit_roc(roc)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        roc = self._compute_roc(close)
        if roc is None:
            return

        prev_roc = self._prev_roc
        prev_prev_roc = self._prev_prev_roc

        if roc > self.config.bubble_threshold and not self._in_bubble:
            self._in_bubble = True
        if roc < 0.0 and self._in_bubble:
            self._in_bubble = False
        self._maybe_latch_short_bubble_condition()

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        risk_hit = False
        if in_position and not self._exit_pending:
            if self._ensure_stop(long=is_long):
                risk_hit = self._stop_hit(is_long=is_long, high=high, low=low)
                if risk_hit:
                    self._reverse_on_flat = True
            else:
                risk_hit = True
        if self._exit_pending or risk_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                self._commit_roc(roc)
                return
            is_long = is_short = False

        if self._has_pending():
            self._commit_roc(roc)
            return

        if not is_long and not is_short and self._reverse_on_flat:
            self._reverse_on_flat = False
            if self._entry_side == "Short":
                self._enter(OrderSide.BUY, close, "Long")
            elif self._entry_side == "Long":
                self._enter(OrderSide.SELL, close, "Short")
            self._commit_roc(roc)
            return

        long_sig = (
            prev_roc is not None
            and prev_prev_roc is not None
            and prev_roc > 0.0
            and prev_prev_roc <= 0.0
            and roc > 0.0
        )
        short_sig = (
            prev_roc is not None
            and prev_prev_roc is not None
            and prev_roc < 0.0
            and prev_prev_roc >= 0.0
            and roc < 0.0
        ) or self._bubble_short(roc, prev_roc)

        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, "Long")
            else:
                self._enter(OrderSide.BUY, close, "Long")
            is_long = True
            is_short = False
        if short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, "Short")
            else:
                self._enter(OrderSide.SELL, close, "Short")

        self._commit_roc(roc)

    def _compute_roc(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) <= int(self.config.roc_length):
            return None
        base = self._closes[-1 - int(self.config.roc_length)]
        return (close / base - 1.0) * 100.0

    def _commit_roc(self, roc: float) -> None:
        self._roc_history.append(roc)
        self._prev_prev_roc = self._prev_roc
        self._prev_roc = roc

    def _maybe_latch_short_bubble_condition(self) -> None:
        if self._short_bubble_condition:
            return
        lookback = int(self.config.bubble_lookback_bars)
        if len(self._roc_history) < lookback:
            return
        prior = list(self._roc_history)[-lookback:]
        if all(v > self.config.bubble_threshold for v in prior):
            self._short_bubble_condition = True

    def _bubble_short(self, roc: float, prev_roc: float | None) -> bool:
        if not self._in_bubble or not self._short_bubble_condition or prev_roc is None:
            return False
        return prev_roc >= self.config.bubble_threshold and roc < self.config.bubble_threshold

    def _stop_hit(self, *, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        return low <= self._stop_price if is_long else high >= self._stop_price

    def _flip(self, side: OrderSide, price: float, label: str) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._stop_price = 0.0
        self._deferred_entry = (side, price, label)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, label = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, label)

    def _ensure_stop(self, *, long: bool) -> bool:
        """Rebuild a missing stop from the actual average entry (e.g. after a restart)."""
        if self._stop_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        pct = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = entry * (1.0 - pct) if long else entry * (1.0 + pct)
        self._entry_side = "Long" if long else "Short"
        return True

    def _enter(self, side: OrderSide, price: float, label: str) -> None:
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
        self._entry_side = label
        pct = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = price * (1.0 - pct) if side == OrderSide.BUY else price * (1.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def on_reset(self) -> None:
        self._closes.clear()
        self._roc_history.clear()
        self._prev_roc = None
        self._prev_prev_roc = None
        self._in_bubble = False
        self._short_bubble_condition = False
        self._entry_side = None
        self._stop_price = 0.0
        self._reverse_on_flat = False
        self._exit_pending = False
        self._deferred_entry = None
