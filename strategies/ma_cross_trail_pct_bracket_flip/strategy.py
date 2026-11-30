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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ma-cross-trail-pct-bracket-flip"


def _fmz_cross_count(previous: int, fast: float, slow: float) -> int:
    """Mirror FMZ ``$.Cross(fast, slow)`` bar-count stance."""
    if fast > slow:
        return previous + 1 if previous > 0 else 1
    if fast < slow:
        return previous - 1 if previous < 0 else -1
    return previous


class MaCrossTrailPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 15
    enter_period: PositiveInt = 2
    trailing_stop_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaCrossTrailPctBracketFlip(Strategy):
    """MA cross streak entry with stepwise percent trailing stop.

    FMZ index 5133 (窜天猴-移动止损版.md). Executable FMZ JavaScript polls ticker
    prices, but entry uses ``$.Cross(fast, slow)`` streak ``>= EnterPeriod`` and
    exits via percent stop plus ratcheting ``holdProfitPrice`` steps. Changelog
    2026-08-20: preserve cross streak when fast == slow (REAL_BUG). Ported to
    completed bars with ``1-HOUR-LAST-EXTERNAL`` (source has no kline period).

    Managed runtime contract: one position, entries only when flat with no pending
    orders; openings go only through the shared capital-fraction decision with the
    Runtime exposure snapshot (replaces balance-based sizing). After a restart without
    stop state the percent stop and hold-profit step are rebuilt from the actual average
    entry price; a net position without a strategy position record is closed. Every exit
    latches: cancel open orders and keep closing reduce-only until actually flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart stop rebuild and
    exit latch.
    """

    def __init__(self, config: MaCrossTrailPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._cross_streak = 0
        self._entry_price = 0.0
        self._vol_stop = 0.0
        self._hold_profit_price = 0.0
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._manage_open_position(high=high, low=low, is_long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if exit_hit:
                self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or is_long or is_short:
            return
        if long_sig:
            self._arm_brackets(entry=close, is_long=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig:
            self._arm_brackets(entry=close, is_long=False)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            self._cross_streak = _fmz_cross_count(
                self._cross_streak,
                float(self._fast.value),
                float(self._slow.value),
            )
            enter_period = int(self.config.enter_period)
            long_sig = self._cross_streak >= enter_period
            short_sig = self._cross_streak <= -enter_period
        return long_sig, short_sig

    def _arm_brackets(self, *, entry: float, is_long: bool) -> None:
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        trail_frac = float(self.config.trailing_stop_pct) / 100.0
        self._entry_price = entry
        if is_long:
            self._vol_stop = entry * (1.0 - stop_frac)
            self._hold_profit_price = entry * (1.0 + trail_frac)
        else:
            self._vol_stop = entry * (1.0 + stop_frac)
            self._hold_profit_price = entry * (1.0 - trail_frac)

    def _manage_open_position(self, *, high: float, low: float, is_long: bool) -> bool:
        entry = self._average_entry()
        if entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._vol_stop <= 0.0 or self._hold_profit_price <= 0.0:
            self._arm_brackets(entry=entry, is_long=is_long)  # restart: rebuild from actual fill
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        trail_step = entry * (float(self.config.trailing_stop_pct) / 100.0)
        if is_long:
            if high > self._hold_profit_price:
                self._vol_stop = self._hold_profit_price * (1.0 - stop_frac)
                self._hold_profit_price += trail_step
            return low <= self._vol_stop
        if low < self._hold_profit_price:
            self._vol_stop = self._hold_profit_price * (1.0 + stop_frac)
            self._hold_profit_price -= trail_step
        return high >= self._vol_stop

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open) if positions[0].avg_px_open else 0.0

    def _clear_brackets(self) -> None:
        self._entry_price = self._vol_stop = self._hold_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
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
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._cross_streak = 0
        self._clear_brackets()
        self._exit_pending = False
