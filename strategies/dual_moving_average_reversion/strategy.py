from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ohlc4(open_price: float, high: float, low: float, close: float) -> float:
    """Return Pine's OHLC4 price source."""
    return (open_price + high + low + close) / 4.0


def simple_average(values: tuple[float, ...], period: int) -> float | None:
    """Return a completed-window SMA, or None while the window is incomplete."""
    if period < 1:
        raise ValueError("SMA period must be positive")
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def order_levels(
    opening_average: float,
    closing_average: float,
    closing_multiplier: float,
    long_shift: float,
    short_shift: float,
) -> tuple[float, float, float]:
    """Return the long entry, short entry, and shared exit limit prices."""
    if min(opening_average, closing_average) <= 0.0:
        raise ValueError("Moving averages must be positive")
    return (
        opening_average * long_shift,
        opening_average * short_shift,
        closing_average * closing_multiplier,
    )


STRATEGY_SLUG = "dual-moving-average-reversion"


class DualMovingAverageReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the dual moving-average reversion strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    opening_period: PositiveInt = 3
    closing_period: PositiveInt = 3
    closing_multiplier: PositiveFloat = 1.0
    long_shift: PositiveFloat = 0.96
    short_shift: PositiveFloat = 1.04
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.25


class DualMovingAverageReversion(Strategy):
    """Preserve the hourly limit-entry behavior of FMZ strategy 432418.

    Each completed bar re-quotes GTC limit orders from SMA-on-OHLC4 levels: when flat, a
    long entry below and a short entry above the opening average; when in a position, a
    reduce-only exit at the closing average (or the opposite entry level, whichever is
    reached first) plus an opposite opening limit at the source entry level.

    Every opening limit goes only through the shared managed capital-fraction decision with
    the Runtime exposure snapshot; the source percent-of-equity allocation (10 percent on
    each side) maps to ``order_fraction`` 0.1 of ``initial_capital`` x ``leverage``. The two
    same-event flat legs are sized in turn and the second counts the first leg's notional
    as reserved exposure. The source netting reversal (one order of target plus position)
    is split into a reduce-only close for the actual position and an opening order for the
    target only, sized while the still-open position counts as gross exposure. Stale quotes
    are cancelled first and replaced only after every cancel is confirmed, so replaced
    orders are never double counted. The added ``stop_loss_pct`` loss exit (not in the
    source) cancels open orders and latches reduce-only closes until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, split reversal, confirmed
    re-quote, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualMovingAverageReversionConfig) -> None:
        super().__init__(config)
        if config.order_fraction * 2 > config.max_total_exposure_fraction:
            raise ValueError("two opening legs of order_fraction exceed the exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        window_size = max(config.opening_period, config.closing_period)
        self.prices: deque[float] = deque(maxlen=window_size)
        self._exit_pending = False
        self._pending_quote: tuple[float, float, float, float] | None = None
        self._last_sizing_reserved = 0.0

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
            self.prices.append(self._bar_source(data))

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        self.prices.append(self._bar_source(bar))
        # A deferred re-quote belongs to the bar that produced it only.
        self._pending_quote = None
        values = tuple(self.prices)
        opening_average = simple_average(values, self.config.opening_period)
        closing_average = simple_average(values, self.config.closing_period)
        if opening_average is None or closing_average is None:
            return

        long_price, short_price, exit_price = order_levels(
            opening_average,
            closing_average,
            self.config.closing_multiplier,
            self.config.long_shift,
            self.config.short_shift,
        )
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        plan = (long_price, short_price, exit_price, close)
        if self._has_pending():
            # Replace stale quotes only after every cancel is confirmed.
            self._pending_quote = plan
            self.cancel_all_orders(self.config.instrument_id)
            return
        self._place_quotes(*plan)

    def on_order_canceled(self, event) -> None:
        if self._pending_quote is None or self._exit_pending or self._has_pending():
            return
        plan = self._pending_quote
        self._pending_quote = None
        self._place_quotes(*plan)

    def _place_quotes(
        self, long_price: float, short_price: float, exit_price: float, close: float,
    ) -> None:
        """Submit the source quotes for the current actual position."""
        net_position = float(self.portfolio.net_position(self.config.instrument_id))
        if net_position == 0.0:
            first = self._open_leg(OrderSide.BUY, long_price, close)
            self._open_leg(OrderSide.SELL, short_price, close, prior=first)
        elif net_position > 0.0:
            self._submit_limit(OrderSide.SELL, net_position, min(exit_price, short_price),
                               reduce_only=True)
            self._open_leg(OrderSide.SELL, short_price, close)
        else:
            self._submit_limit(OrderSide.BUY, abs(net_position), max(exit_price, long_price),
                               reduce_only=True)
            self._open_leg(OrderSide.BUY, long_price, close)

    def _open_leg(
        self,
        side: OrderSide,
        limit_price: float,
        reference_price: float,
        prior: tuple[float, float] | None = None,
    ) -> tuple[float, float] | None:
        """Size one opening limit; return (snapshot reserved, leg notional) when submitted."""
        if prior is None:
            quantity = self._quantity(reference_price)
        else:
            quantity = self._quantity(
                reference_price, prior_leg_notional=prior[1], prior_reserved=prior[0],
            )
        if quantity is None:
            return None
        baseline = self._last_sizing_reserved
        if not self._submit_limit(side, float(quantity), limit_price):
            return None
        notional = float(quantity) * limit_price * float(self.instrument.multiplier)
        return baseline, notional

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_quote = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    @staticmethod
    def _bar_source(bar: Bar) -> float:
        return ohlc4(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _submit_limit(
        self,
        side: OrderSide,
        quantity_value: float,
        price_value: float,
        reduce_only: bool = False,
    ) -> bool:
        """Submit one rounded limit order for the current completed-bar levels."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(quantity_value, round_down=True)
            price = self.instrument.make_price(price_value)
        except ValueError as exc:
            self.log.warning(f"Unable to create limit order: {exc}")
            return False
        if quantity.as_double() <= 0.0:
            return False

        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=price,
            reduce_only=reduce_only,
        )
        self.submit_order(order)
        return True

    def _quantity(
        self,
        price: float,
        prior_leg_notional: float = 0.0,
        prior_reserved: float | None = None,
    ):
        """Use the Runtime snapshot; never assume flat equity or zero reservations.

        ``prior_leg_notional`` is an earlier leg submitted in the same event. It is counted
        once as reserved exposure: only the part the snapshot has not yet observed since
        ``prior_reserved`` (the earlier leg's snapshot) is added.
        """
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            reserved = snapshot.reserved_open_order_exposure
            if prior_leg_notional > 0.0 and prior_reserved is not None:
                observed = max(0.0, reserved - prior_reserved)
                reserved += max(0.0, prior_leg_notional - observed)
            self._last_sizing_reserved = snapshot.reserved_open_order_exposure
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_quote = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.prices.clear()
        self._exit_pending = False
        self._pending_quote = None
        self._last_sizing_reserved = 0.0
