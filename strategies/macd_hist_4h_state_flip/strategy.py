from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-hist-4h-state-flip"


STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


def _validate_managed(config) -> None:
    """Reject configurations that break the static V3 sizing invariants."""
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction must not exceed max_total_exposure_fraction")


def _validate_stop(value: float, name: str = "stop_loss_pct") -> None:
    if not STOP_LOSS_PCT_MIN <= float(value) <= STOP_LOSS_PCT_MAX:
        raise ValueError(f"{name} must be within [{STOP_LOSS_PCT_MIN}, {STOP_LOSS_PCT_MAX}]")


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _MacdHistogram:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.hist: float | None = None
        self._prev_hist: float | None = None

    @property
    def initialized(self) -> bool:
        return self.hist is not None and self._prev_hist is not None

    def update(self, close: float) -> None:
        self._prev_hist = self.hist
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            self.hist = None
            return
        macd = float(self._fast.value) - float(self._slow.value)
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            self.hist = None
            return
        self.hist = macd - float(self._signal.value)

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.hist = None
        self._prev_hist = None


def _macd_hist_state(hist: float, prev_hist: float) -> int:
  """Map 4h MACD histogram slope and sign to Pine macDState codes."""
  if hist > prev_hist and hist > 0.0:
      return 1
  if hist < prev_hist and hist > 0.0:
      return 2
  if hist < prev_hist and hist <= 0.0:
      return 3
  if hist > prev_hist and hist <= 0.0:
      return 4
  return 0


class MacdHist4hStateFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdHist4hStateFlip(Strategy):
    """4-hour MACD histogram state machine on 5-minute chart bars.

    FMZ index 4765 (MacD-Future-Path-Prediction-Strategy.md). Chart ``period: 5m``
    with ``security(..., \"240\", hist)`` state codes 1–4 on histogram slope/sign.
    Long on states 1 or 4; close long on transition 4→3; short on state 2.
    Pine default ``lookahead_on`` is not replicated — uses last completed 4h bar.

    Managed runtime contract (Strategy Refactor V3): one netting position. Openings
    are sized by the shared capital-fraction decision (``initial_capital x leverage x
    order_fraction``, replacing the Pine 100% equity sizing) with the Runtime exposure
    snapshot and no account-balance reads. A signal against an open position closes
    reduce-only first and opens the new side only once ``on_position_closed`` proves
    the account flat with nothing pending (same bar only). The 4→3 long close and the
    added ``stop_loss_pct`` loss exit from the actual average fill cancel open orders
    and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MacdHist4hStateFlipConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        _validate_stop(config.stop_loss_pct)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.macd_bar_type = _derive_bar_type(config.instrument_id, config.macd_bar_spec)
        self._macd = _MacdHistogram(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._macd_state = 0
        self._prev_macd_state = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.macd_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.macd_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.macd_bar_type:
            self._macd.update(data.close.as_double())
            self._update_macd_state()
        elif data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.macd_bar_type:
            self._macd.update(bar.close.as_double())
            self._update_macd_state()
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal_bar(bar, trade=True)

    def _update_macd_state(self) -> None:
        if not self._macd.initialized:
            return
        hist = self._macd.hist
        prev_hist = self._macd._prev_hist
        if hist is None or prev_hist is None:
            return
        state = _macd_hist_state(hist, prev_hist)
        if state == 0:
            state = self._macd_state
        self._prev_macd_state = self._macd_state
        self._macd_state = state

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        if not trade:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return
        if not self._macd.initialized or self._macd_state == 0:
            return

        close = bar.close.as_double()
        state = self._macd_state
        prev_state = self._prev_macd_state

        buy_entry = state == 1 or state == 4
        buy_close = state == 3 and prev_state == 4
        sell_entry = state == 2

        if buy_close and is_long:
            self._latch_exit()
            return

        if buy_entry:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif sell_entry:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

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

    def on_reset(self) -> None:
        self._macd.reset()
        self._macd_state = 0
        self._prev_macd_state = 0
        self._exit_pending = False
        self._deferred_entry = None
