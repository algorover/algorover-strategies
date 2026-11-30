from __future__ import annotations

from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "engulfing-candles"


@dataclass(frozen=True)
class EngulfingSignal:
    """Return the mutually exclusive entry side produced by a completed bar."""

    entry_side: str | None


class EngulfingCandlesModel:
    """Evaluate the source Pine expressions using consecutive completed bars."""

    def __init__(self) -> None:
        self._previous_open: float | None = None
        self._previous_close: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> EngulfingSignal | None:
        """Store one OHLC bar and return its decision once a prior bar exists."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")
        if self._previous_open is None or self._previous_close is None:
            self._remember(open_price, close)
            return None

        bullish = (
            open_price <= self._previous_close
            and open_price < self._previous_open
            and close > self._previous_open
        )
        bearish = (
            open_price >= self._previous_close
            and open_price > self._previous_open
            and close < self._previous_open
        )
        self._remember(open_price, close)
        return EngulfingSignal(entry_side="BUY" if bullish else "SELL" if bearish else None)

    def _remember(self, open_price: float, close: float) -> None:
        self._previous_open = open_price
        self._previous_close = close

    def reset(self) -> None:
        """Restore the model to its pre-data state."""
        self._previous_open = None
        self._previous_close = None


class EngulfingCandlesStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 361783 configuration with managed capital-fraction sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000751
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00091


def _stop_hit(average: float | None, *, long: bool, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed."""
    if average is None or average <= 0.0:
        return True
    if long:
        return low * 100.0 <= average * (100.0 - pct)
    return high * 100.0 >= average * (100.0 + pct)


class EngulfingCandlesStrategy(Strategy):
    """Enter or reverse on the source bullish and bearish engulfing signals.

    Managed runtime contract: one netting position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (``order_fraction`` replaces the
    legacy fixed 1-unit order). An opposite signal closes reduce-only first and opens
    the new side only once flat with no working orders (dropped at the next bar); the
    legacy single 2-unit reversal order is gone. A migration-added ``stop_loss_pct``
    stop from the actual average fill, checked on completed bars, cancels orders and
    latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EngulfingCandlesStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct <= 99.0:
            raise ValueError("stop_loss_pct must be in [0.1, 99]")
        self.instrument: Instrument | None = None
        self.model = EngulfingCandlesModel()
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal = self.model.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not allow_orders:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        position_side = self._position_side()
        if self._exit_pending or (
            position_side is not None
            and _stop_hit(
                self._average_fill(),
                long=position_side == "LONG",
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                pct=float(self.config.stop_loss_pct),
            )
        ):
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(position_side is not None)
            return
        if signal is None or signal.entry_side is None or self._has_pending_orders():
            return

        desired_side = "LONG" if signal.entry_side == "BUY" else "SHORT"
        if position_side == desired_side:
            return
        side = OrderSide.BUY if signal.entry_side == "BUY" else OrderSide.SELL
        close = bar.close.as_double()
        if position_side is not None:
            # Close the opposite side first; open only once actually flat.
            self._pending_reversal = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._exit_pending = False
        self._pending_reversal = None
