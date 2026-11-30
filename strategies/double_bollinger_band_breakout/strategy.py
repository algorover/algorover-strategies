from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAverage:
    """Maintain a Pine-compatible Wilder moving average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._pending.append(value)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
        else:
            self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _Indicators:
    """Compute RSI, dual Bollinger bands, and ATR from completed bars."""

    def __init__(self, rsi_length: int, slow_length: int, fast_length: int, atr_length: int) -> None:
        self.slow_closes: deque[float] = deque(maxlen=slow_length)
        self.fast_closes: deque[float] = deque(maxlen=fast_length)
        self.highs: deque[float] = deque()
        self.lows: deque[float] = deque()
        self.rsi_gain = _WilderAverage(rsi_length)
        self.rsi_loss = _WilderAverage(rsi_length)
        self.atr = _WilderAverage(atr_length)
        self.previous_close: float | None = None
        self.previous_slow_upper: float | None = None
        self.previous_slow_lower: float | None = None
        self.bar_count = 0

    @staticmethod
    def _bands(values: deque[float], length: int) -> tuple[float, float] | None:
        if len(values) < length:
            return None
        basis = sum(values) / length
        deviation = sqrt(sum((value - basis) ** 2 for value in values) / length)
        return basis + deviation, basis - deviation

    def update(
        self,
        high: float,
        low: float,
        close: float,
        slow_length: int,
        fast_length: int,
    ) -> dict[str, float | bool] | None:
        previous_close = self.previous_close
        if previous_close is not None:
            change = close - previous_close
            gain = self.rsi_gain.update(max(change, 0.0))
            loss = self.rsi_loss.update(max(-change, 0.0))
        else:
            gain = loss = None

        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self.atr.update(true_range)
        self.previous_close = close
        self.slow_closes.append(close)
        self.fast_closes.append(close)
        self.highs.append(high)
        self.lows.append(low)
        self.bar_count += 1

        slow = self._bands(self.slow_closes, slow_length)
        fast = self._bands(self.fast_closes, fast_length)
        if gain is None or loss is None or atr is None or slow is None or fast is None:
            if slow is not None:
                self.previous_slow_upper, self.previous_slow_lower = slow
            return None

        if loss == 0.0:
            rsi = 100.0 if gain > 0.0 else 50.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + gain / loss)
        slow_upper, slow_lower = slow
        fast_upper, fast_lower = fast
        crossed_above = (
            self.previous_slow_upper is not None
            and previous_close is not None
            and previous_close <= self.previous_slow_upper
            and close > slow_upper
        )
        crossed_below = (
            self.previous_slow_lower is not None
            and previous_close is not None
            and previous_close >= self.previous_slow_lower
            and close < slow_lower
        )
        self.previous_slow_upper = slow_upper
        self.previous_slow_lower = slow_lower
        return {
            "rsi": rsi,
            "slow_upper": slow_upper,
            "slow_lower": slow_lower,
            "fast_upper": fast_upper,
            "fast_lower": fast_lower,
            "crossed_above": crossed_above,
            "crossed_below": crossed_below,
            "atr": atr,
        }

    def reset(self) -> None:
        self.slow_closes.clear()
        self.fast_closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.rsi_gain.reset()
        self.rsi_loss.reset()
        self.atr.reset()
        self.previous_close = None
        self.previous_slow_upper = None
        self.previous_slow_lower = None
        self.bar_count = 0


STRATEGY_SLUG = "double-bollinger-band-breakout"


def _stop_hit(avg_entry: float | None, high: float, low: float, pct: float, *, is_long: bool) -> bool:
    """Percent stop from the actual average fill; unknown entry fails closed."""
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


class DoubleBollingerBandBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    direction: int = 0
    rsi_length: PositiveInt = 14
    slow_bb_length: PositiveInt = 45
    fast_bb_length: PositiveInt = 31
    use_stop_loss_take_profit: bool = True
    stop_type: str = "strategy_stop"
    swing_lookback: PositiveInt = 10
    swing_increment_pct: PositiveFloat = 1.0
    atr_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 5.0
    risk_reward_ratio: PositiveFloat = 2.0
    trailing_stop: bool = False
    use_strategy_close: bool = True
    allow_direct_reverse: bool = True
    reverse_trades: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DoubleBollingerBandBreakout(Strategy):
    """Port FMZ 437505 using completed daily bars.

    Entries require RSI confirmation, a close outside the fast band, and a
    crossover of the slow band. Position exits retain the source fast-band
    close logic and its selectable strategy, swing, or ATR stop behavior.

    Managed runtime: opening orders go only through the shared capital-fraction decision
    with the Runtime exposure snapshot. A direct reverse closes the open position
    reduce-only first and defers the new entry (and its protection levels) until
    ``on_position_closed`` proves the account flat with no pending orders. Every exit
    cancels open orders and closes reduce-only through a latch that holds until actually
    flat with nothing pending. The added ``stop_loss_pct`` backstop (not in the source)
    applies only while the source protective stop is inactive (disabled, or unknown
    after a restart) and is measured from the actual average entry price.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reverse,
    exit latch and stop_loss_pct backstop.
    """

    def __init__(self, config: DoubleBollingerBandBreakoutConfig) -> None:
        super().__init__(config)
        if config.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0, or 1")
        if config.stop_type not in ("strategy_stop", "swing", "atr"):
            raise ValueError("stop_type must be strategy_stop, swing, or atr")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float, float] | None = None
        if config.fast_bb_length >= config.slow_bb_length:
            raise ValueError("fast_bb_length must be less than slow_bb_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicators = _Indicators(
            int(config.rsi_length),
            int(config.slow_bb_length),
            int(config.fast_bb_length),
            int(config.atr_length),
        )
        self._stop_price = 0.0
        self._initial_stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_high = 0.0
        self._entry_low = 0.0
        self._entry_price = 0.0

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
        values = self._advance(bar, trade=True)
        # A deferred reverse entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if values is None:
            return

        if in_position and (
            self._protective_exit_hit(is_long, high, low) or self._backstop_hit(bar, is_long=is_long)
        ):
            self._clear_protection()
            self._latch_exit(in_position)
            return

        if self._has_pending():
            return

        buy, sell = self._entry_signals(close, values)
        if self.config.reverse_trades:
            buy, sell = sell, buy
        if self.config.direction > 0:
            sell = False
        elif self.config.direction < 0:
            buy = False

        if self.config.use_strategy_close:
            exit_long = is_long and close < float(values["fast_upper"])
            exit_short = is_short and close > float(values["fast_lower"])
            if (exit_long and not sell) or (exit_short and not buy):
                self._clear_protection()
                self._latch_exit(in_position)
                return

        atr = float(values["atr"])
        if buy and not is_long and (self.config.allow_direct_reverse or not is_short):
            self._open_or_flip(OrderSide.BUY, close, high, low, atr, in_position=in_position)
        elif sell and not is_short and (self.config.allow_direct_reverse or not is_long):
            self._open_or_flip(OrderSide.SELL, close, high, low, atr, in_position=in_position)
        elif self.config.trailing_stop and (is_long or is_short):
            self._update_trailing_stop(is_long, high, low)

    def _open_or_flip(
        self, side: OrderSide, close: float, high: float, low: float, atr: float,
        *, in_position: bool,
    ) -> None:
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, high, low, atr)
            self._clear_protection()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter_protected(side, close, high, low, atr)

    def _enter_protected(
        self, side: OrderSide, close: float, high: float, low: float, atr: float,
    ) -> None:
        if self._enter(side, close):
            self._set_protection(side == OrderSide.BUY, close, high, low, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        deferred = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter_protected(*deferred)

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

    def _backstop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill while the source stop is inactive."""
        if self.config.use_stop_loss_take_profit and self._stop_price > 0.0:
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            avg, bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct), is_long=is_long,
        )

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        values = self._indicators.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            int(self.config.slow_bb_length),
            int(self.config.fast_bb_length),
        )
        if not trade:
            return None
        return values

    def _entry_signals(
        self,
        close: float,
        values: dict[str, float | bool],
    ) -> tuple[bool, bool]:
        ready = self._indicators.bar_count > 41
        buy = (
            ready
            and float(values["rsi"]) > 50.0
            and close > float(values["fast_upper"])
            and bool(values["crossed_above"])
        )
        sell = (
            ready
            and float(values["rsi"]) < 50.0
            and close < float(values["fast_lower"])
            and bool(values["crossed_below"])
        )
        return buy, sell

    def _set_protection(self, long: bool, entry: float, high: float, low: float, atr: float) -> None:
        self._entry_price = entry
        self._entry_high = high
        self._entry_low = low
        increment = float(self.config.swing_increment_pct) / 100.0
        if self.config.stop_type == "swing":
            lookback = int(self.config.swing_lookback)
            if long:
                self._stop_price = min(list(self._indicators.lows)[-lookback:]) * (1.0 - increment)
            else:
                self._stop_price = max(list(self._indicators.highs)[-lookback:]) * (1.0 + increment)
        elif self.config.stop_type == "atr":
            average = (high + low + 2.0 * entry) / 4.0
            offset = atr * float(self.config.atr_multiple)
            self._stop_price = average - offset if long else average + offset
        else:
            self._stop_price = low * (1.0 - increment) if long else high * (1.0 + increment)

        if self.config.stop_type == "strategy_stop":
            self._take_profit_price = 0.0
        else:
            risk = abs(entry - self._stop_price)
            reward = risk * float(self.config.risk_reward_ratio)
            self._take_profit_price = entry + reward if long else entry - reward
        self._initial_stop_price = self._stop_price

    def _protective_exit_hit(self, long: bool, high: float, low: float) -> bool:
        if not self.config.use_stop_loss_take_profit or self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return high >= self._stop_price or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _update_trailing_stop(self, long: bool, high: float, low: float) -> None:
        if self._stop_price <= 0.0:
            return
        if long:
            candidate = self._initial_stop_price + max(0.0, high - self._entry_high)
            self._stop_price = max(self._stop_price, candidate)
        else:
            candidate = self._initial_stop_price - max(0.0, self._entry_low - low)
            self._stop_price = min(self._stop_price, candidate)

    def _clear_protection(self) -> None:
        self._stop_price = 0.0
        self._initial_stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_high = 0.0
        self._entry_low = 0.0
        self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self._indicators.reset()
        self._clear_protection()
