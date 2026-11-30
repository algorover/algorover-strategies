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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "jma-capissmo-slope-long"


class _CapissmoJma:
  """Pine Capissmo JMA with configurable power on beta."""

  def __init__(self, length: int, power: int) -> None:
      beta = 0.45 * (length - 1) / (0.45 * (length - 1) + 2)
      self.alpha = beta ** power
      self.one_minus_alpha = 1.0 - self.alpha
      self.one_minus_beta = 1.0 - beta
      self.l0: float | None = None
      self.l1: float | None = None
      self.l3: float | None = None
      self.jma: float | None = None
      self.initialized = False

  def update(self, src: float) -> float | None:
      if self.l0 is None:
          self.l0 = src
          self.l1 = 0.0
          self.l3 = 0.0
          self.jma = 0.0
          return None
      l0_prev = self.l0
      l1_prev = self.l1 or 0.0
      l3_prev = self.l3 or 0.0
      jma_prev = self.jma or 0.0
      l0 = self.one_minus_alpha * src + self.alpha * l0_prev
      beta = 1.0 - self.one_minus_beta
      l1 = (src - l0) * self.one_minus_beta + beta * l1_prev
      l2 = l0 + l1
      l3 = (l2 - jma_prev) * (self.one_minus_alpha ** 2) + (self.alpha ** 2) * l3_prev
      jma = jma_prev + l3
      self.l0, self.l1, self.l3, self.jma = l0, l1, l3, jma
      if not self.initialized:
          self.initialized = True
          return None
      return jma

  def reset(self) -> None:
      self.l0 = None
      self.l1 = None
      self.l3 = None
      self.jma = None
      self.initialized = False


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class JmaCapissmoSlopeLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 200
    jma_power: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class JmaCapissmoSlopeLong(Strategy):
    """Capissmo JMA slope crossover long-only trend follower.

    FMZ index 4111 (多时间轴趋势跟踪策略Multi-Timeframe-Trend-Following-Strategy.md).
  Pine default ``TrendSelectorInput=JMA`` with length 200; enter long on
    ``ta.crossover(Trend, Trend[1])``; close on ``ta.crossunder(Trend, Trend[1])``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: the single long opening goes through the shared
    capital-fraction decision with the Runtime exposure snapshot. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar's low breaches the percentage below the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing
    pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss
    exit and exit latch.
    """

    def __init__(self, config: JmaCapissmoSlopeLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._jma = _CapissmoJma(int(config.ma_length), int(config.jma_power))
        self._prev_trend: float | None = None
        self._prev_prev_trend: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        # A short net position is never opened by this long-only strategy: exit it.
        stop_hit = in_position and (not is_long or self._stop_hit(bar.low.as_double()))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["exit"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signals["entry"] and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, close: float, *, trade: bool) -> dict[str, bool] | None:
        trend = self._jma.update(close)
        if trend is None:
            return None
        prev = self._prev_trend
        prev_prev = self._prev_prev_trend
        self._prev_prev_trend = prev
        self._prev_trend = trend
        if prev is None or prev_prev is None:
            return None
        if not trade:
            return None
        entry = _crossed_over(prev, prev_prev, trend, prev)
        exit_sig = _crossed_under(prev, prev_prev, trend, prev)
        return {"entry": entry, "exit": exit_sig}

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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
            )
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._jma.reset()
        self._prev_trend = None
        self._prev_prev_trend = None
