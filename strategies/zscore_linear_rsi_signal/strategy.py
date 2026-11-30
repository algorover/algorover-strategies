from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "zscore-linear-rsi-signal"


class ZscoreLinearRsiSignalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 14
    signal_alpha: PositiveFloat = 0.5
    risk_adjustment_factor: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ZscoreLinearRsiSignal(Strategy):
    """Z-scored linear blend of RSI and close with percent brackets.

    FMZ index 2956 — 基于Z分数标准化的线性信号量化交易策略-Z-Score-Normalized-Linear-Signal-Quantitative-Trading-Strategy.md.
    ``linear_signal = alpha * rsi + (1-alpha) * close``; z-score uses SMA/stdev over
    the lookback. Long when z below ``-risk_adjustment_factor``, short when above
    ``+risk_adjustment_factor``. Pine re-issues ``strategy.exit`` from the signal-bar
    close whenever the entry condition still holds; opposite signals flip same bar.
    Bracket hits checked on bar close (stop/limit analogue).

    Changelog:
    - 2026-08-12: Refresh TP/SL from close on persistent entry signals; same-bar
      flip on opposite z-threshold (match Pine entry/exit re-issue).
    - 2026-09-26: Strategy Refactor V3. Every opening goes through the shared
      capital-fraction decision with the Runtime exposure snapshot (``_qty``). A flip
      closes reduce-only first and opens only in ``on_position_closed`` once flat with
      no pending orders. Because the bracket stop re-anchors to close while the entry
      condition persists, ``stop_loss_pct`` is also enforced from the actual average
      fill (``avg_px_open``) on completed-bar high/low; it cancels open orders and
      closes reduce-only, latched until flat with nothing pending (restart-safe).
    """

    def __init__(self, config: ZscoreLinearRsiSignalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.lookback_period)
        self._rsi = RelativeStrengthIndex(lb, ma_type=MovingAverageType.WILDER)
        self._signal_sma = SimpleMovingAverage(lb)
        self._linear_history: deque[float] = deque(maxlen=lb)
        self._tp_price = 0.0
        self._sl_price = 0.0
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        z = self._update(bar)
        trade_id = self.config.instrument_id
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if z is None or self._has_pending():
            return
        close = bar.close.as_double()
        threshold = float(self.config.risk_adjustment_factor)
        long_cond = z < -threshold
        short_cond = z > threshold
        if is_long:
            if short_cond and self.config.allow_short:
                self._close_then_enter(OrderSide.SELL, close)
                return
            if long_cond:
                self._set_brackets_long(close)
            elif self._brackets_hit_long(close):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return
        if is_short:
            if long_cond and self.config.allow_long:
                self._close_then_enter(OrderSide.BUY, close)
                return
            if short_cond:
                self._set_brackets_short(close)
            elif self._brackets_hit_short(close):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            return
        if self.config.allow_long and long_cond:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and short_cond:
            self._enter(OrderSide.SELL, close)

    def _close_then_enter(self, side: OrderSide, price: float) -> None:
        """Close reduce-only first; the new side opens only once actually flat."""
        self._deferred_entry = (side, price)
        self._clear_brackets()
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update(self, bar: Bar) -> float | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        alpha = float(self.config.signal_alpha)
        linear = alpha * self._rsi.value + (1.0 - alpha) * close
        self._signal_sma.update_raw(linear)
        self._linear_history.append(linear)
        if not self._signal_sma.initialized or len(self._linear_history) < int(self.config.lookback_period):
            return None
        stdev = pstdev(self._linear_history)
        if stdev <= 0.0:
            return 0.0
        return (linear - self._signal_sma.value) / stdev

    def _set_brackets_long(self, close: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = close * (1.0 + tp)
        self._sl_price = close * (1.0 - sl)

    def _set_brackets_short(self, close: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = close * (1.0 - tp)
        self._sl_price = close * (1.0 + sl)

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def _brackets_hit_long(self, close: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return close >= self._tp_price or close <= self._sl_price

    def _brackets_hit_short(self, close: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return close <= self._tp_price or close >= self._sl_price

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        if side == OrderSide.BUY:
            self._set_brackets_long(price)
        else:
            self._set_brackets_short(price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._rsi.reset()
        self._signal_sma.reset()
        self._linear_history.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
