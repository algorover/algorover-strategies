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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-divergence-mean-reversion"


def deviation_below_ema_pct(close: float, ema: float) -> float:
    """Return the close-to-EMA downside deviation as a percentage."""
    if ema <= 0.0:
        raise ValueError("EMA must be positive")
    return ((ema - close) / ema) * 100.0


def update_sticky_triggers(
    buy_trigger: bool,
    sell_trigger: bool,
    close: float,
    high: float,
    ema: float,
    open_profit: float,
    deviation_threshold_pct: float,
    profit_threshold: float,
) -> tuple[bool, bool]:
    """Return the persistent buy and sell flags after one completed bar."""
    buy_trigger = buy_trigger or (
        deviation_below_ema_pct(close, ema) > deviation_threshold_pct
    )
    sell_trigger = sell_trigger or (high > ema and open_profit > profit_threshold)
    return buy_trigger, sell_trigger


class EmaDivergenceMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the EMA divergence mean-reversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 50
    deviation_threshold_pct: PositiveFloat = 10.0
    profit_threshold: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaDivergenceMeanReversion(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 488281.

    Managed runtime contract: one long position. The source quote-cash amount (100 on a
    100 starting balance) is replaced by ``initial_capital x leverage x order_fraction``
    (1.0 at 1x) from the shared capital-fraction decision, sized at the source limit
    price against the Runtime exposure snapshot. Pine open profit now uses the cached
    position's ``avg_px_open`` and quantity instead of fill bookkeeping, so it survives a
    restart. Migration-added loss exit (not in the source): ``stop_loss_pct`` below the
    actual average fill, checked on completed bar lows and derived from the cached
    position on every bar; it cancels open orders and latches reduce-only closes until
    actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, position-based open
    profit, stop_loss_pct loss exit, exit latch and reduce-only shutdown close.
    """

    def __init__(self, config: EmaDivergenceMeanReversionConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.ema = ExponentialMovingAverage(config.ema_period)
        self.buy_trigger = False
        self.sell_trigger = False
        self._exit_pending = False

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
            self.ema.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        self.ema.update_raw(close)
        instrument_id = self.config.instrument_id
        in_trade = self.portfolio.is_net_long(instrument_id)
        in_position = in_trade or self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
            in_trade = False
        if not self.ema.initialized:
            return

        open_profit = self._open_profit(close) if in_trade else 0.0
        self.buy_trigger, self.sell_trigger = update_sticky_triggers(
            self.buy_trigger,
            self.sell_trigger,
            close,
            high,
            self.ema.value,
            open_profit,
            self.config.deviation_threshold_pct,
            self.config.profit_threshold,
        )

        if self.buy_trigger and not in_trade and not self._has_pending_orders():
            self._submit_entry(bar.open.as_double())
        if self.sell_trigger and in_trade:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _open_profit(self, close: float) -> float:
        """Pine open profit from the actual position (restart-safe, no fill bookkeeping)."""
        return sum(
            (close - float(position.avg_px_open)) * position.quantity.as_double()
            for position in self._open_positions()
            if position.is_long
        )

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        if not positions:
            # Net position without a strategy position record: exit rather than hold it.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                return True
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, limit_price: float) -> None:
        """Submit the source limit order sized by the managed budget at the limit price."""
        assert self.instrument is not None
        try:
            price = self.instrument.make_price(limit_price)
        except ValueError as exc:
            self.log.warning(f"Unable to create entry order: {exc}")
            return
        quantity = self._qty(limit_price)
        if quantity is None:
            return

        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            price=price,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size the opening order from the Runtime snapshot (never assumes flat/zero)."""
        assert self.instrument is not None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.ema.reset()
        self.buy_trigger = False
        self.sell_trigger = False
        self._exit_pending = False
