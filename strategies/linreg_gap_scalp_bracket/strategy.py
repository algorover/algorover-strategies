from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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

STRATEGY_SLUG = "linreg-gap-scalp-bracket"

TradeDirection = Literal["all", "long_only", "short_only"]


def _pine_linreg(values: deque[float], offset: int) -> float | None:
  n = len(values)
  if n == 0:
    return None
  x_mean = (n - 1) / 2.0
  y_mean = sum(values) / n
  denom = sum((x - x_mean) ** 2 for x in range(n))
  if denom == 0.0:
    return values[-1]
  slope = sum(
    (x - x_mean) * (y - y_mean) for x, y in enumerate(values)
  ) / denom
  intercept = y_mean - slope * x_mean
  return intercept + slope * (n - 1 - offset)


def _source_value(bar: Bar, source: str) -> float:
  open_price = bar.open.as_double()
  high = bar.high.as_double()
  low = bar.low.as_double()
  close = bar.close.as_double()
  values = {
    "open": open_price,
    "high": high,
    "low": low,
    "close": close,
    "hl2": (high + low) / 2.0,
    "hlc3": (high + low + close) / 3.0,
    "hlcc4": (high + low + close + close) / 4.0,
    "ohlc4": (open_price + high + low + close) / 4.0,
  }
  return values[source]


class LinregGapScalpBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
  instrument_id: InstrumentId
  bar_type: BarType
  source: str = "close"
  linreg_length: PositiveInt = 14
  linreg_offset: PositiveInt = 1
  gap_pct: PositiveFloat = 0.01
  stop_loss_pct: PositiveFloat = 0.01
  take_profit_pct: PositiveFloat = 0.03
  trade_direction: TradeDirection = "all"
  warmup_days: PositiveInt = 30
  initial_capital: PositiveFloat = 100000.0
  leverage: PositiveFloat = 1.0
  order_fraction: PositiveFloat = 0.3
  max_equivalent_leverage: PositiveFloat = 10.0
  max_total_exposure_fraction: PositiveFloat = 0.36


class LinregGapScalpBracket(Strategy):
  """Linreg channel gap scalping with percent brackets.

  FMZ index 4969 (短期极限空头策略Extreme-Short-term-Scalping-Strategy.md).
  Long when ``close < linreg - gap``; short when ``close > linreg + gap``. Pine
  ``gap_tick``/``fixedTP``/``fixedSL`` tick scalps converted to percent bands
  (100/300/100 ticks × 0.1 USDT at ~100k BTC reference). Source ``period: 4h`` →
  ``4-HOUR-LAST-EXTERNAL``. Review 2026-08-20: flip on opposite ``strategy.entry``
  while positioned (Pine netting), not only via bracket exit.

  Managed runtime contract: openings go only through the shared capital-fraction
  decision with the Runtime exposure snapshot (``order_fraction`` replaces Pine default
  sizing). An opposite signal closes the open position reduce-only first and defers
  the new side until ``on_position_closed`` proves the account flat with no pending
  orders. Bracket hits (the source stop/take-profit, fixed at entry) cancel open
  orders and latch reduce-only closing until flat with nothing pending; no entry on
  that path. After a restart, an open position without armed brackets rebuilds them
  from the actual average entry price; a net position without a strategy position
  record is closed.

  Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
  bracket rebuild from avg_px_open after restart and exit latch.
  """

  def __init__(self, config: LinregGapScalpBracketConfig) -> None:
    super().__init__(config)
    if config.source not in {
      "open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4",
    }:
      raise ValueError(f"Unsupported source: {config.source}")
    if config.trade_direction not in {"all", "long_only", "short_only"}:
      raise ValueError("trade_direction must be all, long_only, or short_only")
    if config.leverage < 1.0:
      raise ValueError("leverage must be >= 1")
    if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
      raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
      raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.001 <= config.stop_loss_pct < 100.0:
      raise ValueError("stop_loss_pct must be at least 0.001 and below 100")
    self._exit_pending = False
    self._deferred_entry: tuple[OrderSide, float] | None = None
    self.instrument: Instrument | None = None
    self.signal_bar_type = config.bar_type
    length = int(config.linreg_length)
    self._values: deque[float] = deque(maxlen=length)
    self._stop_price = 0.0
    self._take_profit_price = 0.0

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
    high = bar.high.as_double()
    low = bar.low.as_double()
    trade_id = self.config.instrument_id
    is_long = self.portfolio.is_net_long(trade_id)
    is_short = self.portfolio.is_net_short(trade_id)
    in_position = is_long or is_short
    exit_hit = in_position and (
      not self._ensure_brackets(is_long=is_long)
      or self._bracket_hit(high=high, low=low, is_long=is_long)
    )
    if self._exit_pending or exit_hit:
      self._clear_brackets()
      if self._latch_exit(in_position):
        self._advance(bar, trade=False)
        return
      is_long = is_short = False
    long_sig, short_sig = self._advance(bar, trade=True)
    if self._has_pending() or (not long_sig and not short_sig):
      return
    close = bar.close.as_double()
    mode = self.config.trade_direction
    if long_sig and mode in {"all", "long_only"}:
      if not is_long:
        self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
    elif short_sig and mode in {"all", "short_only"}:
      if not is_short:
        self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

  def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
    if reverse:
      # Close the opposite position first; open only once actually flat.
      self._clear_brackets()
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

  def _ensure_brackets(self, *, is_long: bool) -> bool:
    """Rebuild missing brackets from the actual average entry; False when impossible."""
    if self._stop_price > 0.0 and self._take_profit_price > 0.0:
      return True
    positions = self.cache.positions_open(
      instrument_id=self.config.instrument_id, strategy_id=self.id,
    )
    if not positions:
      # Net position without a strategy position record: exit rather than hold unprotected.
      return False
    entry = float(positions[0].avg_px_open)
    if entry <= 0.0:
      return False
    self._arm_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
    return True

  def _is_flat(self) -> bool:
    return not self.cache.positions_open(instrument_id=self.config.instrument_id)

  def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
    src = _source_value(bar, self.config.source)
    self._values.append(src)
    length = int(self.config.linreg_length)
    long_sig = short_sig = False
    if len(self._values) >= length:
      reg = _pine_linreg(self._values, int(self.config.linreg_offset))
      if reg is not None:
        close = bar.close.as_double()
        gap = close * float(self.config.gap_pct) / 100.0
        long_sig = close < reg - gap
        short_sig = close > reg + gap
    if not trade:
      return False, False
    return long_sig, short_sig

  def _arm_brackets(self, side: OrderSide, entry: float) -> None:
    sl = float(self.config.stop_loss_pct) / 100.0
    tp = float(self.config.take_profit_pct) / 100.0
    if side == OrderSide.BUY:
      self._stop_price = entry * (1.0 - sl)
      self._take_profit_price = entry * (1.0 + tp)
    else:
      self._stop_price = entry * (1.0 + sl)
      self._take_profit_price = entry * (1.0 - tp)

  def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
    if is_long:
      return low <= self._stop_price or high >= self._take_profit_price
    return high >= self._stop_price or low <= self._take_profit_price

  def _clear_brackets(self) -> None:
    self._stop_price = 0.0
    self._take_profit_price = 0.0

  def _has_pending(self) -> bool:
    return bool(
      self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
      or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
    self._arm_brackets(side, price)

  def _qty(self, price: float):
    """Size one opening from the Runtime snapshot; never assume flat or read balance."""
    try:
      snapshot = account_exposure_snapshot(
        self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
      )
      c = self.config
      multiplier = float(self.instrument.multiplier)
      decision = capital_fraction_decision(
        initial_capital=c.initial_capital,
        leverage=c.leverage,
        order_fraction=c.order_fraction,
        max_total_exposure_fraction=c.max_total_exposure_fraction,
        max_equivalent_leverage=c.max_equivalent_leverage,
        current_equity=snapshot.current_equity,
        current_gross_exposure=snapshot.current_gross_exposure,
        reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
        price=price,
        contract_multiplier=multiplier,
      )
      quantity = round_order_quantity(
        raw_quantity=decision.raw_quantity,
        rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
      )
      minimums = validate_order_minimums(
        quantity=float(quantity),
        price=price,
        contract_multiplier=multiplier,
        min_quantity=(
          float(self.instrument.min_quantity)
          if self.instrument.min_quantity is not None else None
        ),
        min_notional=(
          float(self.instrument.min_notional)
          if self.instrument.min_notional is not None else None
        ),
      )
    except OrderSizingError as error:
      emit_order_sizing_rejection(
        strategy_slug=STRATEGY_SLUG,
        instrument_id=str(self.config.instrument_id),
        error=error,
      )
      return None
    emit_order_sizing_approved(
      strategy_slug=STRATEGY_SLUG,
      instrument_id=str(self.config.instrument_id),
      context={
        "target_notional": decision.target_notional,
        "current_equity": snapshot.current_equity,
        "current_gross_exposure": snapshot.current_gross_exposure,
        "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
        "maximum_notional": decision.maximum_notional,
        "quantity": float(quantity),
        "actual_notional": minimums.actual_notional,
      },
    )
    return quantity

  def on_stop(self) -> None:
    self._deferred_entry = None
    self.cancel_all_orders(self.config.instrument_id)
    self.close_all_positions(self.config.instrument_id, reduce_only=True)
    self.unsubscribe_bars(self.signal_bar_type)

  def on_reset(self) -> None:
    self._values.clear()
    self._clear_brackets()
    self._exit_pending = False
    self._deferred_entry = None
