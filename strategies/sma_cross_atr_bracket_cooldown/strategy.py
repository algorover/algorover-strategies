from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-atr-bracket-cooldown"


class SmaCrossAtrBracketCooldownConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 10
    long_period: PositiveInt = 100
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 2.0
    cooldown_bars: PositiveInt = 10
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossAtrBracketCooldown(Strategy):
    """SMA cross with ATR bracket exits and post-signal cooldown.

    FMZ index 3055 (基于动态ATR和双均线交叉的自适应风险管理策略-Adaptive-Risk-Management-Strategy-Based-on-Dynamic-ATR-and-Moving-Average-Crossover.md).
    Executable Pine: SMA(10)/SMA(100) cross entries; stop/limit from ATR(14)*1.5 with RR=2;
    10-bar cooldown after each signal. UTC time filter defaults to full day (no-op). Source
    ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces risk-percent qty.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source ATR bracket is kept as the signal-close exit and is rebuilt from the actual
    average fill (``avg_px_open``) and the current ATR when no level is recorded (after a
    restart). The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry, then
    latches (cancel orders, keep closing) until flat with nothing pending; a position
    without a strategy record is closed the same way. A flip closes first and opens the
    new side only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCrossAtrBracketCooldownConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_period >= config.long_period:
            raise ValueError("short_period must be less than long_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._short = SimpleMovingAverage(int(config.short_period))
        self._long = SimpleMovingAverage(int(config.long_period))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._bar_index = 0
        self._last_signal_bar: int | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        bracket_hit = False
        if in_position and not risk_exit:
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                self._rebuild_brackets(is_long=is_long)
            bracket_hit = self._bracket_hit(long=is_long, high=high, low=low)

        bullish, bearish = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        elif bracket_hit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            # Re-read: a synchronous fill leaves the account flat; otherwise the close is pending.
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending() or (not bullish and not bearish):
            return
        if self._cooldown_active():
            return
        if not self._atr.initialized:
            return

        if bullish and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
            self._last_signal_bar = self._bar_index
        elif bearish and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)
            self._last_signal_bar = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._atr.handle_bar(bar)

        bullish = bearish = False
        if trade:
            self._bar_index += 1
        if self._short.initialized and self._long.initialized:
            short_val = float(self._short.value)
            long_val = float(self._long.value)
            if prev_short is not None and prev_long is not None and trade:
                bullish = prev_short <= prev_long and short_val > long_val
                bearish = prev_short >= prev_long and short_val < long_val
            self._prev_short = short_val
            self._prev_long = long_val
        return bullish, bearish

    def _cooldown_active(self) -> bool:
        if self._last_signal_bar is None:
            return False
        return (self._bar_index - self._last_signal_bar) < int(self.config.cooldown_bars)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _set_brackets(self, side: OrderSide, entry: float) -> None:
        if not self._atr.initialized:
            return
        offset = float(self._atr.value) * float(self.config.atr_multiplier)
        rr = float(self.config.risk_reward_ratio)
        if side == OrderSide.BUY:
            self._stop_price = entry - offset
            self._take_profit_price = entry + offset * rr
        else:
            self._stop_price = entry + offset
            self._take_profit_price = entry - offset * rr

    def _rebuild_brackets(self, *, is_long: bool) -> None:
        """Restart: rebuild the source ATR bracket from the actual fill and current ATR."""
        entry = self._fill_price()
        if entry is not None:
            self._set_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._set_brackets(side, price)
        return True

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short.reset()
        self._long.reset()
        self._atr.reset()
        self._prev_short = None
        self._prev_long = None
        self._bar_index = 0
        self._last_signal_bar = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
