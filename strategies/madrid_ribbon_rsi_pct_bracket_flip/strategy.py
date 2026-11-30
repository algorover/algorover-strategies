from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "madrid-ribbon-rsi-pct-bracket-flip"

_RIBBON_PERIODS = tuple(range(5, 95, 5))


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._prev_close: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self.period:
            self._avg_gain += gain
            self._avg_loss += loss
            if self._count < self.period:
                return None
            self._avg_gain /= self.period
            self._avg_loss /= self.period
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class MadridRibbonRsiPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    green_threshold: PositiveInt = 13
    red_threshold: PositiveInt = 9
    rsi_oversold: PositiveFloat = 30.0
    rsi_overbought: PositiveFloat = 70.0
    long_take_profit_pct: PositiveFloat = 0.5
    long_stop_loss_pct: PositiveFloat = 1.0
    short_take_profit_pct: PositiveFloat = 0.5
    short_stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MadridRibbonRsiPctBracketFlip(Strategy):
    """Madrid ribbon count with RSI filter and percent brackets.

    FMZ index 5689 (马德里带状RSI增强型多时框EMA趋势策略). Executable Pine:
    count green ribbon EMAs >= 13 with RSI < 30 for long; count red >= 9 with
    RSI > 70 for short; ``strategy.exit`` percent TP/SL at entry. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Review 2026-08-21: ribbon color buckets match Pine ``maColor`` ternary order,
    including flat MA (``ta.change==0``) as lime/red rather than green.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot, only when flat with no pending
    orders. A reversal closes reduce-only first and opens the new side only after
    the old position is closed (``on_position_closed``). A bracket hit cancels open
    orders and closes reduce-only, latched until actually flat with nothing pending;
    the bracket check runs on every completed bar once indicators have advanced.
    After a restart the preset bracket is rebuilt from the actual average fill
    (``avg_px_open``); a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred reversal,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: MadridRibbonRsiPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for stop_pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= stop_pct < 100.0:
                raise ValueError("stop-loss percents must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ribbon_emas = {
            period: ExponentialMovingAverage(period) for period in _RIBBON_PERIODS
        }
        self._ma100 = ExponentialMovingAverage(100)
        self._prev_ribbon: dict[int, float | None] = dict.fromkeys(_RIBBON_PERIODS)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._is_long_entry = True
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar, trade=True)

        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._exit_due(high, low, is_long=is_long)
        )
        if exit_now:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return

        if state["long_entry"] and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)
        elif state["short_entry"] and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._clear_bracket()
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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _exit_due(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bracket check of the held side; fails closed without a strategy position record."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side:
            # Restart (bracket state lost): rebuild the preset bracket from the actual fill.
            self._arm_bracket(entry, long=is_long)
        return self._bracket_hit(high, low, is_long=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        for ema in self._ribbon_emas.values():
            ema.update_raw(close)
        self._ma100.update_raw(close)

        ribbon_values: dict[int, float] = {}
        for period, ema in self._ribbon_emas.items():
            if not ema.initialized:
                return None
            ribbon_values[period] = float(ema.value)

        if not self._ma100.initialized:
            return None
        ma100 = float(self._ma100.value)

        rsi = self._rsi.update(close)
        if rsi is None:
            return None

        count_green = 0
        count_red = 0
        for period in _RIBBON_PERIODS:
            current = ribbon_values[period]
            previous = self._prev_ribbon[period]
            if previous is None:
                self._prev_ribbon[period] = current
                return None
            if current > previous:
                if current > ma100:
                    count_green += 1
                else:
                    count_green += 1
            elif current < previous:
                if current > ma100:
                    count_red += 1
                else:
                    count_red += 1
            elif current > ma100:
                count_green += 1
            elif current < ma100:
                count_red += 1
            self._prev_ribbon[period] = current

        buy_signal = count_green >= int(self.config.green_threshold)
        sell_signal = count_red >= int(self.config.red_threshold)
        long_entry = buy_signal and rsi < float(self.config.rsi_oversold)
        short_entry = sell_signal and rsi > float(self.config.rsi_overbought)

        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry}

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        self._is_long_entry = long
        self._entry_price = entry
        if long:
            self._take_profit_price = entry * (1.0 + float(self.config.long_take_profit_pct) / 100.0)
            self._stop_price = entry * (1.0 - float(self.config.long_stop_loss_pct) / 100.0)
        else:
            self._take_profit_price = entry * (1.0 - float(self.config.short_take_profit_pct) / 100.0)
            self._stop_price = entry * (1.0 + float(self.config.short_stop_loss_pct) / 100.0)
        self._bracket_side = OrderSide.BUY if long else OrderSide.SELL

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._bracket_side = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        # Bracket levels anchor at the signal close of the submitted entry, as in the source.
        self._arm_bracket(price, long=side == OrderSide.BUY)

    def _qty(self, price: float):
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_ribbon = dict.fromkeys(_RIBBON_PERIODS)
        self._clear_bracket()
        self._bracket_side = None
        self._exit_pending = False
        self._deferred_entry = None
