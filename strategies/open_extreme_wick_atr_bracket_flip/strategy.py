from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "open-extreme-wick-atr-bracket-flip"

_SWING = 7


class OpenExtremeWickAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    risk_reward: PositiveFloat = 2.0
    end_of_day: PositiveInt = 1500
    market_always_on: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class OpenExtremeWickAtrBracketFlip(Strategy):
    """Open-equals-low/high breakout entries with ATR swing bracket.

    FMZ index 4556 (开仓高收盘低吃单交易策略Open-High-Close-Low-Breakout-Trading-Strategy.md).
    Long when confirmed ``open == low``; short when ``open == high``. Stop is
    ``lowest(low,7) - ATR`` / ``highest(high,7) + ATR`` frozen at entry; take
    profit is RR times the stop distance from close. Pine gates that stop
    behind a plot toggle (default hidden → ``na``); this port always computes
    the ATR stop. Default ``mktAlwaysOn`` skips the session flatten. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``order_fraction`` replaces
    Pine ``lotSize=1``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens (and arms its bracket) only in ``on_position_closed`` once flat with nothing
    pending. The entry-frozen ATR swing bracket is the loss exit; a position without a
    matching bracket (e.g. after a restart, where the entry ATR/swing cannot be rebuilt
    from a preset distance) or without a strategy position record is closed. Bracket and
    unprotected exits cancel open orders and latch reduce-only closes until flat with
    nothing pending. A zero-range bar meeting both conditions opens nothing (the source's
    two opposite same-bar market orders net to flat).
    """

    def __init__(self, config: OpenExtremeWickAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=_SWING)
        self._lows: deque[float] = deque(maxlen=_SWING)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, dict[str, float | bool]] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        unprotected = in_position and not self._bracket_matches(is_long)
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        close = state["close"]
        if not bool(self.config.market_always_on) and self._past_cutoff(bar):
            if is_long or is_short:
                self.close_all_positions(iid, reduce_only=True)
                self._clear_bracket()
            return

        long_cond = bool(state["long_cond"])
        short_cond = bool(state["short_cond"])
        if not self._has_pending() and long_cond != short_cond:
            if long_cond and not is_long:
                if is_short:
                    self._flip(OrderSide.BUY, close, state)
                    return
                if self._enter(OrderSide.BUY, close):
                    self._arm_bracket(state, long=True)
                    is_long = True
            elif short_cond and not is_short:
                if is_long:
                    self._flip(OrderSide.SELL, close, state)
                    return
                if self._enter(OrderSide.SELL, close):
                    self._arm_bracket(state, long=False)
                    is_short = True

        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return
        hit = False
        if is_long and self._bracket_long:
            hit = close >= self._take_profit_price or close <= self._stop_price
        elif is_short and not self._bracket_long:
            hit = close <= self._take_profit_price or close >= self._stop_price
        if hit:
            self._latch_exit(True)

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized or len(self._highs) < _SWING:
            return None
        return {
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "long_cond": open_px == low,
            "short_cond": open_px == high,
            "long_stop": min(self._lows) - float(self._atr.value),
            "short_stop": max(self._highs) + float(self._atr.value),
        }

    def _arm_bracket(self, state: dict[str, float | bool], *, long: bool) -> None:
        close = float(state["close"])
        rr = float(self.config.risk_reward)
        if long:
            sl = float(state["long_stop"])
            self._stop_price = sl
            self._take_profit_price = close + (close - sl) * rr
            self._bracket_long = True
        else:
            sl = float(state["short_stop"])
            self._stop_price = sl
            self._take_profit_price = close - (sl - close) * rr
            self._bracket_long = False

    def _bracket_matches(self, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return bool(
            positions
            and self._stop_price > 0.0
            and self._take_profit_price > 0.0
            and self._bracket_long == is_long
        )

    def _flip(self, side: OrderSide, price: float, state: dict[str, float | bool]) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_bracket()
        self._deferred_entry = (side, price, state)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, price, state = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if self._enter(side, price):
            self._arm_bracket(state, long=side == OrderSide.BUY)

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
        self._clear_bracket()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _past_cutoff(self, bar: Bar) -> bool:
        dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return dt.hour * 100 + dt.minute >= int(self.config.end_of_day)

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
        return True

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
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._clear_bracket()
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry = None
