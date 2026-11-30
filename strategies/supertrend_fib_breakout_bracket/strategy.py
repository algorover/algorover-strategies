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


STRATEGY_SLUG = "supertrend-fib-breakout-bracket"


class _Hlc3Supertrend:
    """Pine v4 hlc3 SuperTrend from FMZ 3613."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, src: float, close: float, atr: float) -> tuple[bool, bool, float, float]:
        raw_up = src - self.multiplier * atr
        raw_down = src + self.multiplier * atr

        if self.up is None or self.down is None:
            up1, dn1 = raw_up, raw_down
            self.up, self.down = raw_up, raw_down
        else:
            up1, dn1 = self.up, self.down
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, up1) if prev_close > up1 else raw_up
            self.down = min(raw_down, dn1) if prev_close < dn1 else raw_down

        prior_trend = self.trend
        if prior_trend == -1 and close > dn1:
            self.trend = 1
        elif prior_trend == 1 and close < up1:
            self.trend = -1

        self.prev_close = close
        buy_signal = self.trend == 1 and prior_trend == -1
        sell_signal = self.trend == -1 and prior_trend == 1
        return buy_signal, sell_signal, self.up, self.down

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class SupertrendFibBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 4
    atr_multiplier: PositiveFloat = 4.7
    fib_extension: PositiveFloat = 0.382
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class SupertrendFibBreakoutBracket(Strategy):
    """SuperTrend flip with fib limit target and band trail stop.

    FMZ index 3613 (Supertrend-Breakout-Trading-Strategy.md). hlc3 SuperTrend with
    ATR period 4 and multiplier 4.7. On trend flip, Pine ``strategy.entry`` uses
    ``limit=close±(band-gap)×0.382`` (fib extension is above the long close / below
    the short close, so a limit at-or-better fills immediately). While open,
    ``strategy.exit`` trails stop on the active band and keeps that fib level as
    take-profit. Ported as market entry on the flip bar with the fib as TP.
    Source ``period: 1d``.

    Changelog 2026-08-17 review: enter at market on ``buySignal``/``sellSignal``;
    the fib line is the take-profit, not a wait-for-touch entry gate.
    """

    def __init__(self, config: SupertrendFibBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._supertrend = _Hlc3Supertrend(float(config.atr_multiplier))
        self._take_profit: float | None = None
        self._stop_price: float | None = None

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
        result = self._advance(bar, trade=True)
        if result is None:
            return

        buy_signal, sell_signal, up_band, down_band = result
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        stop_hit = tp_hit = False
        if in_position:
            if self._take_profit is None:
                # Restart without bracket state: the fib target is unknown, so exit.
                stop_hit = True
            else:
                self._stop_price = up_band if is_long else down_band
                stop_hit, tp_hit = self._bracket_legs(high, low, is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if tp_hit:
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if self._has_pending():
            return

        side = None
        closing = False
        levels = None
        if buy_signal and not is_long:
            side, closing = OrderSide.BUY, is_short
            levels = (close + (close - up_band) * self.config.fib_extension, up_band)
        elif sell_signal and not is_short:
            side, closing = OrderSide.SELL, is_long
            levels = (close - (down_band - close) * self.config.fib_extension, down_band)
        if closing:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close, *levels)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close, *levels)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = (high + low + close) / 3.0
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            return None
        state = self._supertrend.update(src, close, float(self._atr.value))
        if not trade:
            return None
        return state

    def _bracket_legs(self, high: float, low: float, is_long: bool) -> tuple[bool, bool]:
        """Return (stop_hit, take_profit_hit) against the band stop and fib target."""
        if self._take_profit is None or self._stop_price is None:
            return True, False
        if is_long:
            return low <= self._stop_price, high >= self._take_profit
        return high >= self._stop_price, low <= self._take_profit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, take_profit: float, stop_price: float) -> None:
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
        self._take_profit = take_profit
        self._stop_price = stop_price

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        self._take_profit = self._stop_price = None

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._atr.reset()
        self._supertrend.reset()
        self._take_profit = self._stop_price = None
