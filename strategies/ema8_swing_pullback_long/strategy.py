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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema8-swing-pullback-long"


class Ema8SwingPullbackLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 8
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41
    warmup_days: PositiveInt = 30


class Ema8SwingPullbackLong(Strategy):
    """Dual-pullback EMA8 swing-high breakout — long only.

    FMZ index 4673 (改进型双重-EMA-回撤突破交易策略-Enhanced-Dual-EMA-Pullback-Breakout-Trading-Strategy.md).
    State machine: swing high → pullback to EMA → breakout above swing → second
    pullback to EMA triggers long. Pine has no explicit exit. Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot; entries are
    skipped while long or while any order is working. Because Pine has no exit,
    the migration adds a percent stop (``stop_loss_pct``) from the actual average
    fill checked on completed bars; it cancels orders and latches reduce-only
    closes until actually flat.
    """

    def __init__(self, config: Ema8SwingPullbackLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._highs: deque[float] = deque(maxlen=3)
        self._prev_swing_high: float | None = None
        self._waiting_for_pullback = False
        self._waiting_for_breakout = False
        self._ready_to_trigger = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        enter = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch(is_long)
            return
        if enter and not self._has_pending() and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _swing_high(self) -> bool:
        if len(self._highs) < 3:
            return False
        h2, h1, h0 = list(self._highs)
        return h2 < h1 and h1 > h0

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._ema.update_raw(bar.close.as_double())
        if not self._ema.initialized:
            return False

        ema = float(self._ema.value)
        if self._swing_high():
            self._prev_swing_high = list(self._highs)[-2]
            self._waiting_for_pullback = True
            self._waiting_for_breakout = False
            self._ready_to_trigger = False

        if self._waiting_for_pullback and low <= ema:
            self._waiting_for_pullback = False
            self._waiting_for_breakout = True

        if (
            self._waiting_for_breakout
            and self._prev_swing_high is not None
            and high > self._prev_swing_high
        ):
            self._waiting_for_breakout = False
            self._ready_to_trigger = True

        enter = False
        if trade and self._ready_to_trigger and low <= ema:
            enter = True
            self._ready_to_trigger = False
        return enter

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

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool = False) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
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

    # --------------------------------------------------------------- openings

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._highs.clear()
        self._prev_swing_high = None
        self._waiting_for_pullback = False
        self._waiting_for_breakout = False
        self._ready_to_trigger = False
        self._exit_pending = False
