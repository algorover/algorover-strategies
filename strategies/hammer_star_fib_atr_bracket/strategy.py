from __future__ import annotations

from datetime import timedelta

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


STRATEGY_SLUG = "hammer-star-fib-atr-bracket"


class HammerStarFibAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    atr_min_mult: float = 0.0
    atr_max_mult: float = 3.0
    stop_atr_mult: PositiveFloat = 1.0
    risk_reward: PositiveFloat = 1.0
    fib_level: PositiveFloat = 0.333
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HammerStarFibAtrBracket(Strategy):
    """Hammer / shooting-star fib-body entries with ATR stop and RR target.

    FMZ index 4574 (形态预测策略Hammer-and-Shooting-Star-Pattern-Trading-Strategy.md).
    Pine long when the candle body sits in the upper fib third (hammer) with ATR
    range filter and flat book; short when the body sits in the lower third
    (shooting star). Stop is ATR beyond min(low, low[1]) / max(high, high[1]);
    target is entry-stop distance times R:R. Entries only while flat.
    AutoView sizing/alerts omitted. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces unspecified Pine qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; one position, entries only while flat with nothing
    pending. The ATR stop / R:R target bracket is armed only when the entry is
    submitted and is checked on completed bars; a hit cancels open orders and latches
    reduce-only closes until actually flat with nothing pending. An open position with
    no armed bracket (for example after a restart) is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket armed on submit,
    unprotected-position close and exit latch.
    """

    def __init__(self, config: HammerStarFibAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_atr_mult < 0.1:
            raise ValueError("stop_atr_mult must be at least 0.1")
        if config.atr_min_mult < 0.0 or config.atr_max_mult < 0.0:
            raise ValueError("ATR filter multipliers must be >= 0")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()

        hit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0:
                # Position without an armed bracket (e.g. restart): exit rather than hold.
                hit = True
            elif is_long:
                hit = (
                    self._stop_price > 0.0 and low <= self._stop_price
                ) or (
                    self._take_profit_price > 0.0 and high >= self._take_profit_price
                )
            else:
                hit = (
                    self._stop_price > 0.0 and high >= self._stop_price
                ) or (
                    self._take_profit_price > 0.0 and low <= self._take_profit_price
                )
        if self._exit_pending or hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position:
            return

        if state is None or self._has_pending():
            return
        close = state["close"]
        if state["long"]:
            if self._enter(OrderSide.BUY, close):
                self._arm_bracket(state, long=True)
        elif state["short"]:
            if self._enter(OrderSide.SELL, close):
                self._arm_bracket(state, long=False)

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

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._atr.update_raw(high, low, close)
        prev_high = self._prev_high
        prev_low = self._prev_low
        self._prev_high = high
        self._prev_low = low
        if not self._atr.initialized or prev_high is None or prev_low is None:
            return None
        atr = float(self._atr.value)
        rng = abs(high - low)
        min_mult = float(self.config.atr_min_mult)
        max_mult = float(self.config.atr_max_mult)
        atr_min_ok = rng >= (min_mult * atr) or min_mult == 0.0
        atr_max_ok = rng <= (max_mult * atr) or max_mult == 0.0
        atr_ok = atr_min_ok and atr_max_ok
        fib = float(self.config.fib_level)
        bull_fib = (low - high) * fib + high
        bear_fib = (high - low) * fib + low
        lowest_body = close if close < open_px else open_px
        highest_body = close if close > open_px else open_px
        not_doji = close != open_px
        hammer = lowest_body >= bull_fib and atr_ok and not_doji
        star = highest_body <= bear_fib and atr_ok and not_doji
        stop_size = atr * float(self.config.stop_atr_mult)
        long_stop = (low if low < prev_low else prev_low) - stop_size
        short_stop = (high if high > prev_high else prev_high) + stop_size
        rr = float(self.config.risk_reward)
        return {
            "long": hammer,
            "short": star,
            "high": high,
            "low": low,
            "close": close,
            "long_stop": long_stop,
            "short_stop": short_stop,
            "long_target": close + (close - long_stop) * rr,
            "short_target": close - (short_stop - close) * rr,
        }

    def _arm_bracket(self, state: dict[str, float | bool], *, long: bool) -> None:
        if long:
            self._stop_price = float(state["long_stop"])
            self._take_profit_price = float(state["long_target"])
        else:
            self._stop_price = float(state["short_stop"])
            self._take_profit_price = float(state["short_target"])

    def _clear_bracket(self) -> None:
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
        return True

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._atr.reset()
        self._prev_high = None
        self._prev_low = None
        self._clear_bracket()
