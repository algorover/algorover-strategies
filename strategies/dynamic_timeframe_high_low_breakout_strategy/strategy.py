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


def _breakout_signals(
    high: float,
    low: float,
    previous_close: float | None,
    point_threshold: float,
) -> tuple[bool, bool]:
    """Return the long and short breakout signals for one completed bar."""
    if previous_close is None:
        return False, False
    return (
        high > previous_close + point_threshold,
        low < previous_close - point_threshold,
    )


STRATEGY_SLUG = "dynamic-timeframe-high-low-breakout-strategy"


def _stop_hit(
    *, is_long: bool, avg_entry_price: float | None, low: float, high: float, stop_loss_pct: float,
) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so a bar exactly at the boundary is not missed by rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class DynamicTimeframeHighLowBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    point_threshold: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class DynamicTimeframeHighLowBreakoutStrategy(Strategy):
    """Trade selected-timeframe high/low breakouts around the prior close.

    FMZ strategy 453281 defaults to 60-minute bars and an absolute 60-point
    threshold. A long breakout reverses a short position, while a short
    breakout reverses a long position. When both conditions occur on the same
    bar, the paired source close rules leave the strategy flat.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders. A
    ``stop_loss_pct`` stop from the actual average fill, checked on completed bars,
    latches a reduce-only exit until flat with no pending orders.
    """

    def __init__(self, config: DynamicTimeframeHighLowBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._previous_close: float | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        buy_signal, sell_signal = self._advance(bar, trade=True)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or self._stop_required(bar, is_long, is_short):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if self._has_pending() or (not buy_signal and not sell_signal):
            return

        if buy_signal and sell_signal:
            if is_long or is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            return

        price = bar.close.as_double()
        if buy_signal and not is_long:
            if is_short:
                self._pending_entry = (OrderSide.BUY, price)
                self.close_all_positions(instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.BUY, price)
        elif sell_signal and not is_short:
            if is_long:
                self._pending_entry = (OrderSide.SELL, price)
                self.close_all_positions(instrument_id, reduce_only=True)
            else:
                self._enter(OrderSide.SELL, price)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._pending_entry = None
        self._enter(*pending)

    def _stop_required(self, bar: Bar, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            is_long=is_long,
            avg_entry_price=avg,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        signals = _breakout_signals(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            previous_close=self._previous_close,
            point_threshold=float(self.config.point_threshold),
        )
        self._previous_close = close
        return signals if trade else (False, False)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._exit_pending = False
        self._pending_entry = None
