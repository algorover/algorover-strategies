from __future__ import annotations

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


STRATEGY_SLUG = "ema-cross-risk-management-long"


class _EmaCrossSignals:
    """Calculate a Pine-style EMA and report close-to-EMA crossings."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._closes: list[float] = []
        self._ema: float | None = None
        self._previous_close: float | None = None
        self._previous_ema: float | None = None

    def update(self, close: float) -> tuple[bool, bool]:
        """Return upward and downward crossings for the newest close."""
        self._closes.append(close)
        next_ema = self._next_ema(close)
        cross_up = False
        cross_down = False
        if self._previous_close is not None and self._previous_ema is not None and next_ema is not None:
            cross_up = self._previous_close <= self._previous_ema and close > next_ema
            cross_down = self._previous_close >= self._previous_ema and close < next_ema
        self._previous_close = close
        self._previous_ema = next_ema
        self._ema = next_ema
        return cross_up, cross_down

    def _next_ema(self, close: float) -> float | None:
        if self._ema is None:
            if len(self._closes) < self.period:
                return None
            return sum(self._closes[-self.period :]) / self.period
        alpha = 2.0 / (self.period + 1.0)
        return alpha * close + (1.0 - alpha) * self._ema


class _LongRiskLevels:
    """Maintain entry-based fixed exits and a close-based ratcheting stop."""

    def __init__(self, stop_pct: float, target_pct: float, trailing_pct: float) -> None:
        self.stop_pct = stop_pct / 100.0
        self.target_pct = target_pct / 100.0
        self.trailing_pct = trailing_pct / 100.0
        self.stop: float | None = None
        self.target: float | None = None
        self.trailing: float | None = None

    def start(self, entry_price: float, close: float) -> None:
        self.stop = entry_price * (1.0 - self.stop_pct)
        self.target = entry_price * (1.0 + self.target_pct)
        self.trailing = close * (1.0 - self.trailing_pct)

    def hit(self, low: float, high: float, *, include_trailing: bool = True) -> bool:
        if self.stop is None or self.target is None:
            return False
        fixed_hit = low <= self.stop or high >= self.target
        trailing_hit = include_trailing and self.trailing is not None and low <= self.trailing
        return fixed_hit or trailing_hit

    def update_trailing(self, close: float) -> None:
        candidate = close * (1.0 - self.trailing_pct)
        self.trailing = candidate if self.trailing is None else max(self.trailing, candidate)

    def reset(self) -> None:
        self.stop = None
        self.target = None
        self.trailing = None


class EmaCrossRiskManagementLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 1.0
    target_pct: PositiveFloat = 2.0
    trailing_stop_loss_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class EmaCrossRiskManagementLong(Strategy):
    """Enter long above the daily EMA and manage the position with four exits.

    The trailing level follows closing prices upward and never moves downward
    during a position. A downward EMA crossing closes the position directly;
    fixed stop, target, and trailing levels are checked from bar extremes.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the source's fixed 1-unit ``trade_size`` maps to
    ``order_fraction``). Every exit cancels open orders and closes reduce-only through a
    persistent latch until the account is actually flat with nothing pending. A long
    position this strategy did not open in the current run (e.g. after a restart) rebuilds
    its stop/target from the actual average entry price; a net position without a strategy
    position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and restart
    stop rebuild.
    """

    def __init__(self, config: EmaCrossRiskManagementLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.trailing_stop_loss_pct < 100:
            raise ValueError("trailing_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _EmaCrossSignals(int(config.ema_length))
        self._risk = _LongRiskLevels(
            float(config.stop_loss_pct),
            float(config.target_pct),
            float(config.trailing_stop_loss_pct),
        )
        self._position_observed = False
        self._entry_submitted = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        cross_up, cross_down = self._signals.update(bar.close.as_double())
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        newly_observed = False

        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False

        if not is_long:
            self._position_observed = False
            self._risk.reset()
            if not self._has_pending():
                self._entry_submitted = False
        elif not self._position_observed:
            newly_observed = True
            self._position_observed = True
            if not self._start_risk(bar):
                # Open position with no derivable stop: fail closed through the latch.
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        if is_long:
            risk_hit = self._risk.hit(
                bar.low.as_double(),
                bar.high.as_double(),
                include_trailing=not newly_observed,
            )
            if cross_down or risk_hit:
                self._latch_exit(True)
                return
            self._risk.update_trailing(bar.close.as_double())
        elif cross_up:
            self._enter_long(bar.close.as_double())

    def _start_risk(self, bar: Bar) -> bool:
        """Arm stop/target/trailing for a newly observed long position.

        A position opened by this run keeps the source's first-bar-open anchor. Any other
        position (e.g. after a restart without recorded levels) anchors on the actual
        average entry price; returns False when no strategy position record exists.
        """
        entry_submitted = self._entry_submitted
        self._entry_submitted = False
        if entry_submitted:
            self._risk.start(bar.open.as_double(), bar.close.as_double())
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = max((float(p.avg_px_open) for p in positions), default=0.0)
        if entry <= 0.0:
            return False
        self._risk.start(entry, bar.close.as_double())
        return True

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._entry_submitted = True
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = _EmaCrossSignals(int(self.config.ema_length))
        self._risk.reset()
        self._position_observed = False
        self._entry_submitted = False
        self._exit_pending = False
