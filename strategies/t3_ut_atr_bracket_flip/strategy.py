from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
            return value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class T3State:
    def __init__(self, period: int, factor: float = 0.7) -> None:
        self._emas = [PineEma(period) for _ in range(6)]
        self.factor = factor

    def update(self, close: float) -> float:
        values: list[float] = []
        current = close
        for ema in self._emas:
            current = ema.update(current)
            values.append(current)
        b3 = self.factor
        c1 = -(b3**3)
        c2 = 3.0 * b3**2 + 3.0 * b3**3
        c3 = -6.0 * b3**2 - 3.0 * b3 - 3.0 * b3**3
        c4 = 1.0 + 3.0 * b3 + b3**3 + 3.0 * b3**2
        return c1 * values[5] + c2 * values[4] + c3 * values[3] + c4 * values[2]

    def reset(self) -> None:
        for ema in self._emas:
            ema.reset()


class _AtrTrail:
    def __init__(self, atr_period: int, key: float) -> None:
        self._atr = AverageTrueRange(atr_period, ma_type=MovingAverageType.WILDER)
        self._key = key
        self.value: float | None = None
        self._prev_src: float | None = None

    def update(self, high: float, low: float, close: float, src: float) -> float | None:
        self._atr.update_raw(high, low, close)
        if not self._atr.initialized:
            self._prev_src = src
            return None
        n_loss = self._key * float(self._atr.value)
        prior = 0.0 if self.value is None else self.value
        prior_src = src if self._prev_src is None else self._prev_src
        if src > prior and prior_src > prior:
            self.value = max(prior, src - n_loss)
        elif src < prior and prior_src < prior:
            self.value = min(prior, src + n_loss)
        elif src > prior:
            self.value = src - n_loss
        else:
            self.value = src + n_loss
        self._prev_src = src
        return self.value

    def reset(self) -> None:
        self._atr.reset()
        self.value = None
        self._prev_src = None


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "t3-ut-atr-bracket-flip"


class T3UtAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    t3_length: PositiveInt = 100
    atr_key: PositiveFloat = 1.0
    atr_period: PositiveInt = 50
    risk_reward_ratio: PositiveFloat = 1.0
    use_heikin_ashi: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class T3UtAtrBracketFlip(Strategy):
    """T3 filter plus UT Bot ATR trail with entry brackets.

    FMZ index 5257 (Adaptive-Moving-Stop-Line-Trading-Strategy.md). Executable Pine:
    long when ``close < T3`` and UT ``buy`` (src above ATR trail with EMA cross); short
    when ``close > T3`` and UT ``sell``; ``strategy.exit`` stop/limit at ``entry ± nLoss``
    and ``entry ± nLoss*RR``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Heikin-Ashi
    ``src`` approximated from bar OHLC when enabled; T3 filter always uses regular close
    (Pine ``xPrice3 = close`` separate from HA ``src``).

    2026-08-20: Split T3 (regular close) from UT/entry ``src`` (HA when enabled).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry (with its bracket) until ``on_position_closed`` proves
    the account flat with no pending orders. A bracket stop/target hit cancels open orders
    and latches reduce-only closing until flat with nothing pending. An open position
    without recorded bracket levels (e.g. after a restart) is closed through the same
    latch because the entry ATR distance is unknown.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch and restart protection.
    """

    def __init__(self, config: T3UtAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_key < 0.1:
            raise ValueError("atr_key (bracket stop distance) must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._t3 = T3State(int(config.t3_length))
        self._trail = _AtrTrail(int(config.atr_period), float(config.atr_key))
        self._ha_open: float | None = None
        self._prev_bar_close: float | None = None
        self._prev_src: float | None = None
        self._prev_trail: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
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
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (
            in_position and (self._stop_price is None or self._target_price is None)
        ):
            # Latched exit, or a position without recorded bracket levels (restart).
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._manage_brackets(bar):
            return
        buy_sig, sell_sig, n_loss, entry_src = self._advance(bar, trade=True)
        if self._has_pending():
            return
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, entry_src, n_loss)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._set_brackets(entry_src, n_loss, long=side == OrderSide.BUY)
        self._enter(side, entry_src)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, n_loss = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._set_brackets(price, n_loss, long=side == OrderSide.BUY)
        self._enter(side, price)

    def _ha_src(self, bar: Bar) -> tuple[float, float, float, float]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if not self.config.use_heikin_ashi:
            return open_, high, low, close
        ha_close = (open_ + high + low + close) / 4.0
        ha_open = (
            (self._ha_open + self._prev_bar_close) / 2.0
            if self._ha_open is not None and self._prev_bar_close is not None
            else (open_ + close) / 2.0
        )
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        self._ha_open = ha_open
        self._prev_bar_close = close
        return ha_open, ha_high, ha_low, ha_close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float, float]:
        bar_close = bar.close.as_double()
        bar_high = bar.high.as_double()
        bar_low = bar.low.as_double()
        _, ha_high, ha_low, src = self._ha_src(bar)
        t3 = self._t3.update(bar_close)
        buy_signal3 = bar_close < t3
        sell_signal3 = bar_close > t3

        prev_src = self._prev_src
        prev_trail = self._prev_trail
        trail = self._trail.update(bar_high, bar_low, bar_close, src)
        n_loss = 0.0
        buy_sig = sell_sig = False
        if trail is not None and self._trail._atr.initialized:
            n_loss = float(self.config.atr_key) * float(self._trail._atr.value)
        if (
            trade
            and prev_src is not None
            and prev_trail is not None
            and trail is not None
        ):
            above = _crossed_over(prev_src, prev_trail, src, trail)
            below = _crossed_under(prev_src, prev_trail, src, trail)
            buy = src > trail and above
            sell = src < trail and below
            buy_sig = buy and buy_signal3
            sell_sig = sell and sell_signal3
        if trail is not None:
            self._prev_trail = trail
        self._prev_src = src
        return buy_sig, sell_sig, n_loss, src

    def _set_brackets(self, entry: float, n_loss: float, *, long: bool) -> None:
        rr = float(self.config.risk_reward_ratio)
        if long:
            self._stop_price = entry - n_loss
            self._target_price = entry + n_loss * rr
        else:
            self._stop_price = entry + n_loss
            self._target_price = entry - n_loss * rr

    def _manage_brackets(self, bar: Bar) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._stop_price is None or self._target_price is None:
            return False
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            self._stop_price = None
            self._target_price = None
            return False
        if is_long:
            if low <= self._stop_price or high >= self._target_price:
                self._latch_exit(True)
                self._stop_price = None
                self._target_price = None
                return True
        elif is_short:
            if high >= self._stop_price or low <= self._target_price:
                self._latch_exit(True)
                self._stop_price = None
                self._target_price = None
                return True
        return False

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self._t3.reset()
        self._trail.reset()
        self._ha_open = None
        self._prev_bar_close = None
        self._prev_src = None
        self._prev_trail = None
        self._stop_price = None
        self._target_price = None
