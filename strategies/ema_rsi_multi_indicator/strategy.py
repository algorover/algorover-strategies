from __future__ import annotations

from datetime import timedelta
from typing import Literal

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


PositionSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "ema-rsi-multi-indicator"


class PineEma:
    """Calculate Pine EMA state seeded from the first close."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, close: float) -> float:
        if self.value is None:
            self.value = close
        else:
            self.value = self.alpha * close + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class WilderAverage:
    """Calculate Pine RMA state seeded by a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class PineRsi:
    """Calculate Pine RSI from Wilder averages of close changes."""

    def __init__(self, period: int) -> None:
        self._gains = WilderAverage(period)
        self._losses = WilderAverage(period)
        self._previous_close: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        average_gain = self._gains.update(max(change, 0.0))
        average_loss = self._losses.update(max(-change, 0.0))
        if average_gain is not None and average_loss is not None:
            if average_loss == 0.0:
                self.value = 100.0
            elif average_gain == 0.0:
                self.value = 0.0
            else:
                self.value = 100.0 - 100.0 / (1.0 + average_gain / average_loss)
        self._previous_close = close

    def reset(self) -> None:
        self._gains.reset()
        self._losses.reset()
        self._previous_close = None
        self.value = None


def signal_side(
    *,
    previous_short_ema: float,
    previous_medium_ema: float,
    short_ema: float,
    medium_ema: float,
    long_term_ema: float,
    rsi: float,
    close: float,
    overbought: float,
    oversold: float,
) -> PositionSide:
    """Return the Pine entry direction, or zero when neither signal is active."""
    crossed_above = short_ema > medium_ema and previous_short_ema <= previous_medium_ema
    crossed_below = short_ema < medium_ema and previous_short_ema >= previous_medium_ema
    if crossed_above and rsi < overbought and close > long_term_ema:
        return 1
    if crossed_below and rsi > oversold and close < long_term_ema:
        return -1
    return 0


class EmaRsiMultiIndicatorConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 454364."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 4
    medium_ema_period: PositiveInt = 12
    long_term_ema_period: PositiveInt = 48
    rsi_period: PositiveInt = 14
    overbought: PositiveFloat = 70.0
    oversold: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    # Legacy fixed 1.0 BTC at the 63,924.6 USDT median daily close
    # (2026-05-22..2026-08-20) / (100,000 x 10).
    order_fraction: PositiveFloat = 0.0639
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class EmaRsiMultiIndicatorStrategy(Strategy):
    """Trade EMA crossovers with the source RSI and long-term EMA filters.

    V3 topology: one netting position with signal reversal. Openings are sized by the
    shared managed capital-fraction decision against the Runtime snapshot of current
    equity, the position and reserved opening orders. A reversal closes the actual
    position reduce-only first and opens the new side only in ``on_position_closed``
    once flat with no working orders, so the new side is never sized while the old
    side is open. Migration-added loss exit: ``stop_loss_pct`` from the actual
    average fill (long below, short above), checked on completed bars; it cancels
    open orders and latches reduce-only closes until actually flat with no pending
    orders, and depends only on ``avg_px_open`` so it also protects a position found
    after a restart.
    """

    def __init__(self, config: EmaRsiMultiIndicatorConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.short_ema = PineEma(config.short_ema_period)
        self.medium_ema = PineEma(config.medium_ema_period)
        self.long_term_ema = PineEma(config.long_term_ema_period)
        self.rsi = PineRsi(config.rsi_period)
        self._previous_short_ema: float | None = None
        self._previous_medium_ema: float | None = None
        self._pending_reversal: tuple[PositionSide, float] | None = None
        self._exit_pending = False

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
        target = self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        position = self._position()
        if self._exit_pending or (position is not None and self._stop_hit(bar, position)):
            self._latch_exit(position is not None)
            return
        if target == 0 or self._has_pending():
            return
        self._submit_market_target(target, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> PositionSide:
        """Advance the source indicators; return the Pine entry direction or zero."""
        close = bar.close.as_double()
        previous_short_ema = self._previous_short_ema
        previous_medium_ema = self._previous_medium_ema
        short_ema = self.short_ema.update(close)
        medium_ema = self.medium_ema.update(close)
        long_term_ema = self.long_term_ema.update(close)
        self.rsi.update(close)

        ready = (
            previous_short_ema is not None
            and previous_medium_ema is not None
            and self.rsi.initialized
        )
        target: PositionSide = 0
        if allow_orders and ready:
            assert self.rsi.value is not None
            target = signal_side(
                previous_short_ema=previous_short_ema,
                previous_medium_ema=previous_medium_ema,
                short_ema=short_ema,
                medium_ema=medium_ema,
                long_term_ema=long_term_ema,
                rsi=self.rsi.value,
                close=close,
                overbought=self.config.overbought,
                oversold=self.config.oversold,
            )

        self._previous_short_ema = short_ema
        self._previous_medium_ema = medium_ema
        return target

    # ------------------------------------------------------------ position state

    def _position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _current_side(self) -> PositionSide:
        position = self._position()
        if position is None:
            return 0
        return 1 if position.is_long else -1

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

    # --------------------------------------------------------------- risk exit

    def _stop_hit(self, bar: Bar, position) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        average = float(position.avg_px_open)
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if position.is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    # ---------------------------------------------------------------- openings

    def _submit_market_target(self, target: PositionSide, price: float) -> None:
        """Pine reversal and no-pyramiding semantics: close first, open once flat."""
        current_side = self._current_side()
        if target == 0 or target == current_side:
            return
        if current_side != 0:
            self._pending_reversal = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(target, price)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._position() is not None or self._has_pending():
            return
        self._pending_reversal = None
        target, price = pending
        self._enter(target, price)

    def _enter(self, target: PositionSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float) -> Quantity | None:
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
        self.short_ema.reset()
        self.medium_ema.reset()
        self.long_term_ema.reset()
        self.rsi.reset()
        self._previous_short_ema = None
        self._previous_medium_ema = None
        self._pending_reversal = None
        self._exit_pending = False
