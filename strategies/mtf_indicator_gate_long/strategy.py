from __future__ import annotations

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

STRATEGY_SLUG = "mtf-indicator-gate-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfIndicatorGateLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gate1_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    gate2_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    gate3_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    gate4_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    gate5_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    gate6_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    use_percent_change: bool = False
    stop_loss_pct: PositiveFloat = 0.03
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfIndicatorGateLong(Strategy):
    """MTF indicator gate long-only with percent bracket exits.

    FMZ index 4097 (Multi-Timeframe-Trend-Tracking-Strategy.md / Intellitrader).
    Pine ``buy`` requires all six timeframe bool passes plus ``pc_logic``; with default
    inputs every indicator filter is disabled so each ``bool_*`` is false and ``buy``
    never fires (honest zero-trade default). Long entry on rising ``buy``; exit at 1%
    take-profit or 3% stop-loss. Source ``basePeriod: 1h`` → gate engine on ``1-HOUR``.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    Bracket exits latch reduce-only closes until actually flat with nothing pending. A long
    without bracket state (restart) rebuilds the percent bracket from ``avg_px_open``; a
    long without a strategy position record, or an unexpected short, is closed.
    """

    def __init__(self, config: MtfIndicatorGateLongConfig) -> None:
        super().__init__(config)
        if not 0.0 < config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction between 0 and 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gate_bar_types = (
            _derive_bar_type(config.instrument_id, config.gate1_bar_spec),
            _derive_bar_type(config.instrument_id, config.gate2_bar_spec),
            _derive_bar_type(config.instrument_id, config.gate3_bar_spec),
            _derive_bar_type(config.instrument_id, config.gate4_bar_spec),
            _derive_bar_type(config.instrument_id, config.gate5_bar_spec),
            _derive_bar_type(config.instrument_id, config.gate6_bar_spec),
        )
        self._passes = [False] * 6
        self._prev_buy = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        seen: set[BarType] = set()
        for bar_type in (self.signal_bar_type, *self._gate_bar_types):
            if bar_type in seen:
                continue
            seen.add(bar_type)
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type in self._gate_bar_types:
            self._advance_gate(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        gate_bar = bar.bar_type in self._gate_bar_types
        if gate_bar:
            self._advance_gate(bar)
        if bar.bar_type != self.signal_bar_type:
            return

        # Risk exits run on every completed signal bar, including one that is also a gate bar.
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if is_long and self._stop_price <= 0.0 and positions:
            # Restart without bracket state: rebuild the percent bracket from the actual fill.
            self._set_brackets(float(positions[0].avg_px_open))
        # Long-only: an unexpected short or a long without a strategy position record is
        # closed rather than held unprotected.
        risk_hit = is_short or (is_long and (
            not positions or self._stop_price <= 0.0 or self._bracket_hit(high=high, low=low)
        ))
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
        if gate_bar:
            # Source routing: a signal bar that is also a gate bar is not evaluated for entry.
            return
        long_edge = self._advance_signal(bar, trade=True)
        if long_edge is None or self._has_pending():
            return
        if long_edge and not is_long:
            close = bar.close.as_double()
            if self._enter(close):
                self._set_brackets(close)

    def _set_brackets(self, entry: float) -> None:
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct))
        self._take_profit_price = entry * (1.0 + float(self.config.take_profit_pct))

    def _advance_gate(self, bar: Bar) -> None:
        # Pine defaults: all indicator Use flags false → bool_tf stays false.
        try:
            index = self._gate_bar_types.index(bar.bar_type)
        except ValueError:
            return
        self._passes[index] = False

    def _buy_signal(self) -> bool:
        pc_logic = True
        if self.config.use_percent_change:
            pc_logic = False
        return all(self._passes) and pc_logic

    def _advance_signal(self, bar: Bar, *, trade: bool) -> bool | None:
        buy = self._buy_signal()
        long_edge = buy and not self._prev_buy
        self._prev_buy = buy
        if not trade:
            return None
        return long_edge

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, close: float) -> bool:
        qty = self._qty(close)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            )
        )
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
        self._clear_brackets()
        return False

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
        seen: set[BarType] = set()
        for bar_type in (self.signal_bar_type, *self._gate_bar_types):
            if bar_type in seen:
                continue
            seen.add(bar_type)
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._passes = [False] * 6
        self._prev_buy = False
        self._clear_brackets()
        self._exit_pending = False
