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
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossover_action(
    previous_adaptive: float,
    previous_reference: float,
    adaptive: float,
    reference: float,
) -> str | None:
    """Return the PineScript entry action for the two completed bars."""
    if reference > adaptive and previous_reference <= previous_adaptive:
        return "BUY"
    if reference < adaptive and previous_reference >= previous_adaptive:
        return "SELL"
    return None


class _Ema:
    """Calculate PineScript-style EMA values seeded by the first sample."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value = 0.0
        self.initialized = False

    def update_raw(self, value: float) -> float:
        if not self.initialized:
            self.value = value
            self.initialized = True
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False


class _AdaptiveLines:
    """Maintain both six-stage TEMA-derived lines from the FMZ source."""

    def __init__(self, period: int) -> None:
        self.ha_open: float | None = None
        self.adaptive_emas = [_Ema(period) for _ in range(6)]
        self.reference_emas = [_Ema(period) for _ in range(6)]

    @staticmethod
    def _update_line(value: float, emas: list[_Ema]) -> float:
        first = emas[0].update_raw(value)
        second = emas[1].update_raw(first)
        third = emas[2].update_raw(second)
        tema_first = 3.0 * first - 3.0 * second + third
        fourth = emas[3].update_raw(tema_first)
        fifth = emas[4].update_raw(fourth)
        sixth = emas[5].update_raw(fifth)
        tema_second = 3.0 * fourth - 3.0 * fifth + sixth
        return 2.0 * tema_first - tema_second

    def update_raw(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float]:
        """Return `(adaptive_line, reference_line)` for one completed bar."""
        ohlc4 = (open_price + high + low + close) / 4.0
        self.ha_open = ohlc4 if self.ha_open is None else (ohlc4 + self.ha_open) / 2.0
        heikin_source = (ohlc4 + self.ha_open + high + low) / 4.0
        reference_source = (high + low + close) / 3.0
        return (
            self._update_line(heikin_source, self.adaptive_emas),
            self._update_line(reference_source, self.reference_emas),
        )

    def reset(self) -> None:
        self.ha_open = None
        for ema in self.adaptive_emas + self.reference_emas:
            ema.reset()


class AdaptiveMovingAverageCrossoverMomentumBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ adaptive moving-average crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 55
    order_fraction: PositiveFloat = 1.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 14


class AdaptiveMovingAverageCrossoverMomentumBreakout(Strategy):
    """Bar-based migration of FMZ strategy 442256."""

    def __init__(
        self,
        config: AdaptiveMovingAverageCrossoverMomentumBreakoutConfig,
    ) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.lines = _AdaptiveLines(config.ema_length)
        self.previous_adaptive: float | None = None
        self.previous_reference: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        adaptive, reference = self.lines.update_raw(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        previous_adaptive = self.previous_adaptive
        previous_reference = self.previous_reference
        self.previous_adaptive = adaptive
        self.previous_reference = reference
        if not trade or previous_adaptive is None or previous_reference is None:
            return
        if self._has_pending_orders():
            return

        action = crossover_action(
            previous_adaptive,
            previous_reference,
            adaptive,
            reference,
        )
        if action == "BUY" and not self.portfolio.is_net_long(self.config.instrument_id):
            self._submit_entry(
                OrderSide.BUY,
                price=bar.close.as_double(),
                reversing=self.portfolio.is_net_short(self.config.instrument_id),
            )
        elif action == "SELL" and not self.portfolio.is_net_short(self.config.instrument_id):
            self._submit_entry(
                OrderSide.SELL,
                price=bar.close.as_double(),
                reversing=self.portfolio.is_net_long(self.config.instrument_id),
            )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, *, price: float, reversing: bool) -> None:
        """Size a managed entry and include the existing position in a netting reversal."""
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            current_position_quantity = abs(float(self.portfolio.net_position(self.config.instrument_id))) if reversing else 0.0
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity + current_position_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-moving-average-crossover-momentum-breakout",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return
        except ValueError:
            return
        emit_order_sizing_approved(
            strategy_slug="adaptive-moving-average-crossover-momentum-breakout",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "reversing": reversing,
            },
        )
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.lines.reset()
        self.previous_adaptive = None
        self.previous_reference = None
