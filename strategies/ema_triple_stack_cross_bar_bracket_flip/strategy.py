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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-triple-stack-cross-bar-bracket-flip"


class EmaTripleStackCrossBarBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 20
    medium_ema_length: PositiveInt = 50
    slow_ema_length: PositiveInt = 200
    long_stop_low_mult: PositiveFloat = 0.97
    long_take_high_mult: PositiveFloat = 1.12
    short_stop_low_mult: PositiveFloat = 0.97
    short_take_high_mult: PositiveFloat = 1.50
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaTripleStackCrossBarBracketFlip(Strategy):
    """Triple EMA stack crossover with bar-level bracket exits.

    FMZ index 5039 (Exponential-Moving-Average-Crossover-Strategy.md). Long when
    EMA(20) crosses above EMA(50) with both above EMA(200); short on the inverse
    crossunder with both below EMA(200). Brackets use signal-bar low/high multipliers
    (long stop low*0.97, tp high*1.12; short stop low*0.97, tp high*1.5). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine
    cash sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The bracket levels are fixed from the signal bar at entry
    (the long stop is below the entry bar low; the Pine short stop ``low*0.97`` is breached
    by the first completed bar after entry, so shorts exit on that bar). Bracket exits
    cancel open orders and close reduce-only through a latch until flat with nothing
    pending. An opposite signal closes first and opens only from ``on_position_closed``
    once flat. An open position without recorded bracket levels (e.g. after a restart)
    is closed through the same latch because the signal-bar levels cannot be rebuilt.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    latched bracket exits and restart protection.

    Changelog 2026-08-20: logic review — EMA20/50/200 stack cross and bar bracket
    multipliers match Pine; no code changes.
    """

    def __init__(self, config: EmaTripleStackCrossBarBracketFlipConfig) -> None:
        super().__init__(config)
        if not (
            config.fast_ema_length < config.medium_ema_length < config.slow_ema_length
        ):
            raise ValueError("EMA lengths must satisfy fast < medium < slow")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not config.long_stop_low_mult < 1.0:
            raise ValueError("long_stop_low_mult must be below 1 (loss exit below the signal low)")
        if not config.short_stop_low_mult <= 1.0:
            raise ValueError("short_stop_low_mult must be at most 1 (first-bar short exit)")
        if not config.long_take_high_mult > 1.0:
            raise ValueError("long_take_high_mult must be above 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._medium = ExponentialMovingAverage(int(config.medium_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_medium: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        enter_long, enter_short = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return

        side: OrderSide | None = None
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close, low, high)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, low, high)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, low, high = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, low, high)

    def _open(self, side: OrderSide, price: float, low: float, high: float) -> None:
        if not self._enter(side, price):
            return
        if side == OrderSide.BUY:
            self._stop_price = low * float(self.config.long_stop_low_mult)
            self._take_profit_price = high * float(self.config.long_take_high_mult)
        else:
            self._stop_price = low * float(self.config.short_stop_low_mult)
            self._take_profit_price = high * float(self.config.short_take_high_mult)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Position without recorded brackets (restart): exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_medium = self._prev_medium
        self._fast.update_raw(close)
        self._medium.update_raw(close)
        self._slow.update_raw(close)
        enter_long = enter_short = False
        if self._fast.initialized and self._medium.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            medium_val = float(self._medium.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_medium is not None:
                cross_up = _crossed_over(prev_fast, prev_medium, fast_val, medium_val)
                cross_dn = _crossed_under(prev_fast, prev_medium, fast_val, medium_val)
                if cross_up and fast_val > slow_val and medium_val > slow_val:
                    enter_long = True
                if cross_dn and medium_val < slow_val and fast_val < slow_val:
                    enter_short = True
            self._prev_fast = fast_val
            self._prev_medium = medium_val
        return enter_long, enter_short

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id, strategy_id=self.id
            )
        )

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

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._medium.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_medium = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
