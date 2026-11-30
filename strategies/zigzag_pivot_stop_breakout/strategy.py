from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "zigzag-pivot-stop-breakout"


class ZigzagPivotStopBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.48
    warmup_days: PositiveInt = 20


class ZigzagPivotStopBreakout(Strategy):
    """Candle ZigZag pivot stop breakout long/short.

    FMZ index 2953 — 基于ZigZag的趋势追踪策略ZigZag-Based-Trend-Following-Strategy.md
    (Noro ZZ v1.0). Tracks uplevel/dnlevel from candle-color ZigZag pivots; Pine places stop
    entries at uplevel+mintick (long) and dnlevel-mintick (short). Bar-only substitute uses
    same-bar breakout when high/low crosses those levels. Weekly ``request.security`` alt TF
    is replaced by the configured bar type; default shorts are disabled like Pine.

    2026-08-12: Fix Pine ``highest(2)``/``lowest(2)`` to include the current bar; first ZigZag
    pivot no longer seeds uplevel/dnlevel (Pine ``dot[1]`` is na).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. With shorts
    enabled a reversal closes reduce-only first and opens only once flat with no
    working orders. The source has no exit while shorts are disabled, so a
    ``stop_loss_pct`` loss exit (not in the source) from the actual average fill is
    checked on completed bars; it cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: ZigzagPivotStopBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._direction = 0
        self._prev_is_up: bool | None = None
        self._prev_is_down: bool | None = None
        self._highs2: deque[float] = deque(maxlen=2)
        self._lows2: deque[float] = deque(maxlen=2)
        self._dot: float | None = None
        self._uplevel = 0.0
        self._dnlevel = 0.0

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
            self._advance_levels(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance_levels(bar)
        # A staged reversal that could not open before the next bar is stale.
        self._pending_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._pct_stop_due(is_long, is_short, high, low):
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return
        triggers = self._triggers(high, low)
        if triggers is None:
            return
        long_trigger, short_trigger = triggers
        close = bar.close.as_double()
        position_open = is_long or is_short

        if long_trigger and self.config.allow_long and not is_long:
            self._open_or_stage(OrderSide.BUY, close, position_open=position_open, close_sent=False)
        elif short_trigger and self.config.allow_short and not is_short:
            self._open_or_stage(OrderSide.SELL, close, position_open=position_open, close_sent=False)

    def _triggers(self, high: float, low: float) -> tuple[bool, bool] | None:
        if self._uplevel <= 0.0 or self._dnlevel <= 0.0:
            return None
        tick = self.instrument.price_increment.as_double() if self.instrument else 0.0
        return high >= self._uplevel + tick, low <= self._dnlevel - tick

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _pct_stop_due(self, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        """Added loss exit: completed bar beyond stop_loss_pct from the actual average fill.

        A position without a usable average fill (e.g. after a restart) fails closed.
        """
        if not (is_long or is_short):
            return False
        average = self._average_entry()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _advance_levels(self, bar: Bar) -> None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_up = close >= open_
        is_down = close <= open_
        zz: float | None = None

        # Append first so maxlen=2 matches Pine highest(2)/lowest(2) (includes current bar).
        self._highs2.append(high)
        self._lows2.append(low)

        if self._prev_is_up is not None and self._prev_is_down is not None:
            old_direction = self._direction
            if self._prev_is_up and is_down:
                self._direction = -1
            elif self._prev_is_down and is_up:
                self._direction = 1
            if self._prev_is_up and is_down and old_direction != -1 and len(self._highs2) >= 2:
                zz = max(self._highs2)
            elif self._prev_is_down and is_up and old_direction != 1 and len(self._lows2) >= 2:
                zz = min(self._lows2)

        self._prev_is_up = is_up
        self._prev_is_down = is_down

        if zz is not None and zz > 0.0:
            prev_dot = self._dot
            self._dot = zz
            # Pine: first ``dot`` has ``dot[1]`` as na, so levels stay unset until the 2nd pivot.
            if prev_dot is not None:
                if self._dot > prev_dot:
                    self._uplevel = self._dot
                if self._dot < prev_dot:
                    self._dnlevel = self._dot

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._direction = 0
        self._prev_is_up = None
        self._prev_is_down = None
        self._highs2.clear()
        self._lows2.clear()
        self._dot = None
        self._uplevel = 0.0
        self._dnlevel = 0.0
        self._pending_entry = None
        self._exit_pending = False
