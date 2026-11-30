from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AthDipTripleEntryLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dip1_pct: PositiveFloat = 10.0
    dip2_pct: PositiveFloat = 15.0
    dip3_pct: PositiveFloat = 20.0
    recovery_threshold_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90


class AthDipTripleEntryLong(Strategy):
    """ATH drawdown triple-scale long entries with recovery exit.

    FMZ index 3883 (Multi-level-ATH-Dynamic-Tracking-Triple-Entry-Strategy.md).
    Executable Pine: track ATH from prior-bar highs; buy at 10%/15%/20% drawdown
    tiers (once each); reset flags on new ATH; ``close_all`` when close recovers
    within 5% of ATH. Each add uses one managed ``order_fraction``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    - 2026-08-17: Allow all dip tiers on one bar (Pine uses separate ``if`` blocks).
    """

    _MAX_DIP_TIERS = 3

    def __init__(self, config: AthDipTripleEntryLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        total = float(config.order_fraction) * self._MAX_DIP_TIERS
        if total > float(config.max_total_exposure_fraction) + 1e-12:
            raise ValueError(
                "order_fraction * 3 must be <= max_total_exposure_fraction",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._all_time_high: float | None = None
        self._prev_high: float | None = None
        self._dip1_bought = False
        self._dip2_bought = False
        self._dip3_bought = False
        self._unfilled_add_notional = 0.0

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
        if self._has_pending():
            return
        self._unfilled_add_notional = 0.0
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if signals["sell"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._dip1_bought = False
            self._dip2_bought = False
            self._dip3_bought = False
            return
        if signals["buy_dip1"] and not self._dip1_bought:
            self._enter(close)
            self._dip1_bought = True
        if signals["buy_dip2"] and not self._dip2_bought:
            self._enter(close)
            self._dip2_bought = True
        if signals["buy_dip3"] and not self._dip3_bought:
            self._enter(close)
            self._dip3_bought = True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        if self._all_time_high is None:
            self._all_time_high = high
            self._prev_high = high
            return None
        prior_ath = self._all_time_high
        if prev_high is not None and prev_high > prior_ath:
            self._dip1_bought = False
            self._dip2_bought = False
            self._dip3_bought = False
        if prev_high is not None:
            self._all_time_high = max(prior_ath, prev_high)
        self._prev_high = high
        if not trade or self._all_time_high <= 0.0:
            return None
        percent_drop = (self._all_time_high - close) / self._all_time_high * 100.0
        dip1 = float(self.config.dip1_pct)
        dip2 = float(self.config.dip2_pct)
        dip3 = float(self.config.dip3_pct)
        recovery = float(self.config.recovery_threshold_pct)
        recovery_level = self._all_time_high * (1.0 - recovery / 100.0)
        return {
            "buy_dip1": percent_drop >= dip1,
            "buy_dip2": percent_drop >= dip2,
            "buy_dip3": percent_drop >= dip3,
            "sell": close >= recovery_level,
        }

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        reserved_open_order_exposure = max(reserved_open_order_exposure, self._unfilled_add_notional)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="ath-dip-triple-entry-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        self._unfilled_add_notional += float(minimums.actual_notional)
        emit_order_sizing_approved(strategy_slug="ath-dip-triple-entry-long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double(), "current_gross_exposure": current_gross_exposure, "reserved_open_order_exposure": reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._all_time_high = None
        self._prev_high = None
        self._dip1_bought = False
        self._dip2_bought = False
        self._dip3_bought = False
        self._unfilled_add_notional = 0.0
