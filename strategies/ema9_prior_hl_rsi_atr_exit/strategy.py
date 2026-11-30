from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema9-prior-hl-rsi-atr-exit"


class Ema9PriorHlRsiAtrExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 9
    medium_ema_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 2.0
    stop_atr_mult: PositiveFloat = 1.5
    trail_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema9PriorHlRsiAtrExit(Strategy):
    """EMA(9) prior-close cross with RSI filter and refreshed ATR brackets.

    FMZ index 3058 (基于动态双均线追踪止损策略Dynamic-Dual-Moving-Average-Trailing-Stop-Strategy.md).
    Executable Pine: ``crossover(close[1], ema9)`` with ``close >= high[1]``, RSI<70,
    ``close > ema20 - atr`` for long; symmetric short. Multiple ``strategy.exit`` calls
    refresh stop at ``close - 1.5*atr``, trail at ``close - 2*atr``, profit at
    ``close + tpMult*atr`` each bar. EMA50/200 plots omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Short bracket uses symmetric ATR offsets (Pine reused long
    formulas).
    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A flip closes the open position reduce-only first and defers
    the new entry (with its signal-bar close/ATR exits) until ``on_position_closed`` proves
    the account flat with no pending orders. The source ATR exits are refreshed from each
    bar close, so they do not bound loss from entry; the added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a bar breaches that percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    Changelog 2026-08-13: refresh exits after indicator update with current close/ATR
    before same-bar hit check (Pine ``strategy.exit`` uses current bar values).
    """

    def __init__(self, config: Ema9PriorHlRsiAtrExitConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.stop_atr_mult < 0.01 or config.trail_atr_mult < 0.01:
            raise ValueError("stop_atr_mult and trail_atr_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._medium_ema = ExponentialMovingAverage(int(config.medium_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_prev_close: float | None = None
        self._prev_short_ema: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._trail_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        # Always advance indicators, even while exiting.
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if in_position and self._atr.initialized:
            atr = float(self._atr.value)
            self._refresh_exits(close=close, atr=atr, long=is_long)
            if self._exit_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_exits()
                is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if not self._atr.initialized or not self._rsi.initialized:
            return

        atr = float(self._atr.value)
        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the old position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_exits()
            return
        self._enter(side, close, atr)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_prev_close = self._prev_prev_close
        prev_short = self._prev_short_ema
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._short_ema.update_raw(close)
        self._medium_ema.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = short_sig = False
        if (
            trade
            and prev_close is not None
            and prev_prev_close is not None
            and prev_short is not None
            and prev_high is not None
            and prev_low is not None
            and self._short_ema.initialized
            and self._medium_ema.initialized
            and self._rsi.initialized
            and self._atr.initialized
        ):
            short_val = float(self._short_ema.value)
            medium_val = float(self._medium_ema.value)
            rsi_val = float(self._rsi.value)
            atr_val = float(self._atr.value)
            near_medium = close > medium_val - atr_val
            long_sig = (
                crossed_over(prev_prev_close, prev_short, prev_close, short_val)
                and close >= prev_high
                and rsi_val < 70.0
                and near_medium
            )
            short_sig = (
                crossed_under(prev_prev_close, prev_short, prev_close, short_val)
                and close <= prev_low
                and rsi_val > 30.0
                and near_medium
            )

        self._prev_prev_close = prev_close
        self._prev_close = close
        self._prev_high = high
        self._prev_low = low
        if self._short_ema.initialized:
            self._prev_short_ema = float(self._short_ema.value)
        return long_sig, short_sig

    def _refresh_exits(self, *, close: float, atr: float, long: bool) -> None:
        stop_mult = float(self.config.stop_atr_mult)
        trail_mult = float(self.config.trail_atr_mult)
        tp_mult = float(self.config.take_profit_atr_mult)
        if long:
            self._stop_price = close - stop_mult * atr
            self._trail_price = close - trail_mult * atr
            self._take_profit_price = close + tp_mult * atr
        else:
            self._stop_price = close + stop_mult * atr
            self._trail_price = close + trail_mult * atr
            self._take_profit_price = close - tp_mult * atr

    def _exit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._trail_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            stops = [p for p in (self._stop_price, self._trail_price) if p > 0.0]
            if stops and low <= max(stops):
                return True
            return self._take_profit_price > 0.0 and high >= self._take_profit_price
        stops = [p for p in (self._stop_price, self._trail_price) if p > 0.0]
        if stops and high >= min(stops):
            return True
        return self._take_profit_price > 0.0 and low <= self._take_profit_price

    def _clear_exits(self) -> None:
        self._stop_price = 0.0
        self._trail_price = 0.0
        self._take_profit_price = 0.0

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price, atr)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr: float) -> None:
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
        self._refresh_exits(close=price, atr=atr, long=side == OrderSide.BUY)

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
        self._exit_pending = False
        self._deferred_entry = None
        self._short_ema.reset()
        self._medium_ema.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_close = None
        self._prev_prev_close = None
        self._prev_short_ema = None
        self._prev_high = None
        self._prev_low = None
        self._clear_exits()
