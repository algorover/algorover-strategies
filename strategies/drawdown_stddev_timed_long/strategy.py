from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _population_stdev(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5


STRATEGY_SLUG = "drawdown-stddev-timed-long"


class DrawdownStddevTimedLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 50
    std_dev_length: PositiveInt = 50
    std_dev_threshold: float = -1.0
    exit_bars: PositiveInt = 35
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DrawdownStddevTimedLong(Strategy):
    """Long on extreme drawdown versus rolling mean minus std dev; timed exit.

    FMZ index 3590 (Statistical-Deviation-Based-Market-Extreme-Drawdown-Strategy.md).
    Pine: ``drawdown = (close - highest(high,L)) / highest * 100``; enter long when
    ``drawdown <= meanDrawdown + stdDevThreshold * stdev(drawdown)`` while flat;
    ``strategy.close`` after ``exitBars``. Long only. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: initial port; ``ta.stdev`` uses population divisor per Pine.
    Changelog 2026-08-17: timed ``strategy.close`` runs even with inflight orders
    (pending gated entries only).
    Changelog 2026-09-25: Strategy Refactor V3. Entries go only through the shared
    managed capital-fraction decision with the Runtime exposure snapshot. Added
    ``stop_loss_pct`` loss exit from the actual average entry price on completed bars
    with a persistent exit latch (cancel open orders, keep closing reduce-only until flat
    with nothing pending). ``_in_trade`` is set only when an entry is actually submitted
    and is cleared when a stop exit completes.
    """

    def __init__(self, config: DrawdownStddevTimedLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.lookback_period)
        std_len = int(config.std_dev_length)
        self._highs: deque[float] = deque(maxlen=lookback + 2)
        self._drawdowns: deque[float] = deque(maxlen=std_len + 2)
        self._bars_since_entry = 0
        self._in_trade = False
        self._exit_pending = False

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
        go_long = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and not self._exit_pending and self._stop_hit(bar.low.as_double()):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
            self._in_trade = False
            self._bars_since_entry = 0
        if go_long is None:
            return

        close = bar.close.as_double()

        if is_long:
            self._bars_since_entry += 1
            if self._bars_since_entry >= int(self.config.exit_bars):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_trade = False
                self._bars_since_entry = 0
            return

        if self._has_pending():
            return

        if go_long and not self._in_trade and self._enter(close):
            self._in_trade = True
            self._bars_since_entry = 0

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
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> bool | None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        lookback = int(self.config.lookback_period)
        std_len = int(self.config.std_dev_length)
        if len(self._highs) < lookback:
            return None

        peak_high = max(list(self._highs)[-lookback:])
        drawdown = ((close - peak_high) / peak_high) * 100.0 if peak_high > 0.0 else 0.0
        self._drawdowns.append(drawdown)
        if len(self._drawdowns) < std_len:
            return None

        window = list(self._drawdowns)[-std_len:]
        mean_drawdown = sum(window) / std_len
        drawdown_std = _population_stdev(window)
        threshold = mean_drawdown + float(self.config.std_dev_threshold) * drawdown_std
        if not trade:
            return None
        return drawdown <= threshold

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._drawdowns.clear()
        self._bars_since_entry = 0
        self._in_trade = False
        self._exit_pending = False
