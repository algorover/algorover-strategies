from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "g-channel-ema-atr-bracket-flip"

@dataclass(frozen=True)
class GChannelValue:
    upper: float
    lower: float
    bullish: bool | None


def _next_barssince(previous: int | None, condition: bool) -> int | None:
    if condition:
        return 0
    if previous is None:
        return None
    return previous + 1


class GChannel:
    def __init__(self, length: int) -> None:
        self.length = length
        self.upper: float | None = None
        self.lower: float | None = None
        self.previous_close: float | None = None
        self.bullish: bool | None = None
        self._bars_since_cross_up: int | None = None
        self._bars_since_cross_down: int | None = None

    def update_raw(self, close: float) -> GChannelValue:
        previous_upper = self.upper if self.upper is not None else 0.0
        previous_lower = self.lower if self.lower is not None else 0.0
        width_step = (previous_upper - previous_lower) / self.length
        upper = max(close, previous_upper) - width_step
        lower = min(close, previous_lower) + width_step

        cross_up = False
        cross_down = False
        if self.previous_close is not None and self.upper is not None and self.lower is not None:
            cross_up = previous_lower < self.previous_close and lower > close
            cross_down = previous_upper < self.previous_close and upper > close
        self._bars_since_cross_up = _next_barssince(self._bars_since_cross_up, cross_up)
        self._bars_since_cross_down = _next_barssince(self._bars_since_cross_down, cross_down)
        if self._bars_since_cross_up is not None and self._bars_since_cross_down is not None:
            self.bullish = self._bars_since_cross_down <= self._bars_since_cross_up

        self.upper = upper
        self.lower = lower
        self.previous_close = close
        return GChannelValue(upper=upper, lower=lower, bullish=self.bullish)

    def reset(self) -> None:
        self.upper = None
        self.lower = None
        self.previous_close = None
        self.bullish = None
        self._bars_since_cross_up = None
        self._bars_since_cross_down = None


class GChannelEmaAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    g_channel_length: PositiveInt = 100
    ema_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 2.0
    take_profit_atr_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GChannelEmaAtrBracketFlip(Strategy):
    """G-Channel regime with EMA filter and ATR bracket entries.

    FMZ index 4003 (Multi-Indicator-Trend-Following-Strategy-with-Dynamic-Channel-
    and-Moving-Average-Trading-System.md). Long when G-Channel bullish and close
    below EMA; short when bearish and close above EMA. Skips consecutive same-side
    signals via last-signal flags. Entry brackets at 2×ATR stop and 4×ATR target.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-18: review — G-Channel ``bullish`` uses Pine
    ``barssince(crossdn) <= barssince(crossup)`` with crossup/crossdn definitions.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry (with its brackets) until ``on_position_closed`` proves
    the account flat with no pending orders. A bracket hit (TP or SL) cancels open orders
    and latches reduce-only closing until flat with nothing pending; no entry on that bar.
    After a restart without recorded bracket state, the SL/TP distances are rebuilt from
    the position's ``avg_px_open`` with the current ATR, or the position is closed through
    the latch when ATR is not ready or no strategy position record exists.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: GChannelEmaAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._channel = GChannel(int(config.g_channel_length))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._last_was_buy = False
        self._last_was_sell = False
        self._stop_price = 0.0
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(is_long, high, low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending() or not self._atr.initialized:
            return
        buy_sig, sell_sig = signals
        close = bar.close.as_double()
        atr = float(self._atr.value)
        if buy_sig:
            if is_long:
                return
            side = OrderSide.BUY
            self._last_was_buy = True
            self._last_was_sell = False
        elif sell_sig:
            if is_short:
                return
            side = OrderSide.SELL
            self._last_was_sell = True
            self._last_was_buy = False
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, atr)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def _exit_hit(self, is_long: bool, high: float, low: float) -> bool:
        """Bracket check; rebuilds missing bracket state from the actual average entry."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            atr = float(self._atr.value) if self._atr.initialized else 0.0
            if entry <= 0.0 or atr <= 0.0:
                return True
            self._set_brackets(entry=entry, atr=atr, long=is_long)
        return self._bracket_hit(is_long, high, low)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        channel = self._channel.update_raw(close)
        self._ema.update_raw(close)
        self._atr.handle_bar(bar)
        if channel.bullish is None or not self._ema.initialized:
            return None
        ema_val = float(self._ema.value)
        buy_condition = channel.bullish and close < ema_val
        sell_condition = not channel.bullish and close > ema_val
        if not trade:
            return buy_condition, sell_condition
        buy_sig = buy_condition and not self._last_was_buy
        sell_sig = sell_condition and not self._last_was_sell
        return buy_sig, sell_sig

    def _set_brackets(self, *, entry: float, atr: float, long: bool) -> None:
        sl = atr * float(self.config.stop_atr_mult)
        tp = atr * float(self.config.take_profit_atr_mult)
        if long:
            self._stop_price = entry - sl
            self._take_profit_price = entry + tp
        else:
            self._stop_price = entry + sl
            self._take_profit_price = entry - tp

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._set_brackets(entry=price, atr=atr, long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._channel.reset()
        self._ema.reset()
        self._last_was_buy = False
        self._last_was_sell = False
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
