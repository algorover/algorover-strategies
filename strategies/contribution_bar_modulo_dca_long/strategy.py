from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def dca_due(bar_index: int, frequency: int, bar_minutes: int) -> bool:
    """Return whether the Pine bar-index modulo DCA condition is true.

    On daily bars Pine uses ``bar_index % (frequency * 28) == 0``; on monthly
    bars it uses ``bar_index % frequency == 0``. Other supported Pine periods
    map to their documented multipliers.
    """
    if frequency <= 0:
        return False
    if bar_minutes >= 43_200:
        modulus = frequency
    elif bar_minutes >= 10_080:
        modulus = frequency * 4
    elif bar_minutes >= 1_440:
        modulus = frequency * 28
    else:
        modulus = frequency * 28 * 24
    return bar_index % modulus == 0


class ContributionBarModuloDcaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: PositiveFloat = 100_000.0
    order_fraction: PositiveFloat = 0.10
    frequency: PositiveInt = 12
    warmup_days: PositiveInt = 7


class ContributionBarModuloDcaLong(Strategy):
    """Bar-index modulo contribution DCA on the configured timeframe.

    FMZ index 4387 (定期定额投资策略Dollar-Cost-Averaging-Investment-Strategy.md).
    Executable Pine on the active timeframe buys ``contribution / close`` when the
    bar-index modulo schedule is zero. Source ``period: 1d`` with
    ``frequency=12`` → ``1-DAY-LAST-EXTERNAL`` and modulus ``frequency * 28``.
    """

    def __init__(self, config: ContributionBarModuloDcaLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bar_index = -1
        bar_minutes = int(config.bar_type.spec.timedelta.total_seconds() // 60)
        self._bar_minutes = bar_minutes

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
        due = self._advance(bar, trade=True)
        if not due or self._has_pending():
            return
        close = bar.close.as_double()
        if close <= 0.0:
            return
        self._submit_contribution(close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        self._bar_index += 1
        if not trade:
            return False
        return dca_due(self._bar_index, int(self.config.frequency), self._bar_minutes)

    def _submit_contribution(self, price: float) -> None:
        assert self.instrument is not None
        try:
            # 每次定投都用实际持仓和未成交开仓单重新核算总敞口。
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="contribution-bar-modulo-dca-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        emit_order_sizing_approved(
            strategy_slug="contribution-bar-modulo-dca-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional,
                     "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bar_index = -1
