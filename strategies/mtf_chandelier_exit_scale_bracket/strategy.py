from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _CeSignal:
    buy: bool
    sell: bool
    direction: int


STRATEGY_SLUG = "mtf-chandelier-exit-scale-bracket"


class _ChandelierExit:
    def __init__(self, *, atr_period: int, atr_multiplier: float, use_close: bool) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_close = use_close
        self._highs: deque[float] = deque(maxlen=atr_period)
        self._lows: deque[float] = deque(maxlen=atr_period)
        self._closes: deque[float] = deque(maxlen=atr_period)
        self._true_ranges: list[float] = []
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, *, high: float, low: float, close: float) -> _CeSignal:
        true_range = self._true_range(high=high, low=low)
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        buy = False
        sell = False
        if self._atr is not None and len(self._highs) == self.atr_period:
            atr_distance = self.atr_multiplier * self._atr
            highest = max(self._closes) if self.use_close else max(self._highs)
            lowest = min(self._closes) if self.use_close else min(self._lows)
            raw_long_stop = highest - atr_distance
            raw_short_stop = lowest + atr_distance
            previous_long_stop = (
                self._long_stop if self._long_stop is not None else raw_long_stop
            )
            previous_short_stop = (
                self._short_stop if self._short_stop is not None else raw_short_stop
            )
            long_stop = raw_long_stop
            short_stop = raw_short_stop
            if self._previous_close is not None and self._previous_close > previous_long_stop:
                long_stop = max(raw_long_stop, previous_long_stop)
            if self._previous_close is not None and self._previous_close < previous_short_stop:
                short_stop = min(raw_short_stop, previous_short_stop)

            previous_direction = self._direction
            if close > previous_short_stop:
                self._direction = 1
            elif close < previous_long_stop:
                self._direction = -1
            buy = self._direction == 1 and previous_direction == -1
            sell = self._direction == -1 and previous_direction == 1
            self._long_stop = long_stop
            self._short_stop = short_stop

        self._previous_close = close
        return _CeSignal(buy=buy, sell=sell, direction=self._direction)

    def _true_range(self, *, high: float, low: float) -> float:
        if self._previous_close is None:
            return high - low
        return max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )

    def _update_atr(self, true_range: float) -> None:
        if self._atr is not None:
            self._atr = (self._atr * (self.atr_period - 1) + true_range) / self.atr_period
            return
        self._true_ranges.append(true_range)
        if len(self._true_ranges) < self.atr_period:
            return
        self._atr = sum(self._true_ranges) / self.atr_period

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._atr = None
        self._long_stop = None
        self._short_stop = None
        self._direction = 1


class MtfChandelierExitScaleBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    atr_period: PositiveInt = 4
    htf_atr_period: PositiveInt = 22
    atr_multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 5.0
    take_profit_1_pct: PositiveFloat = 5.0
    take_profit_2_pct: PositiveFloat = 10.0
    take_profit_3_pct: PositiveFloat = 15.0
    take_profit_1_amount_pct: PositiveFloat = 10.0
    take_profit_2_amount_pct: PositiveFloat = 15.0
    take_profit_3_amount_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfChandelierExitScaleBracket(Strategy):
    """MTF Chandelier Exit flip with scaled take-profits and stop.

    FMZ index 3618 (Multi-Timeframe-Supertrend-Quantitative-Trading-Strategy.md).
    Source ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m). HTF
    ``request.security`` D/W → native ``1-DAY`` / ``1-WEEK`` CE direction filters.
    Partial ``strategy.exit`` legs approximated via sequential reduce-only clips.
    Pine equity-scaled qty replaced by managed capital-fraction entry sizing.
    2026-08-17: C1 10m→1h LTF ATR/highest length 22→4; D/W keep 22.
    A CE reverse closes the open side first and opens the opposite ``entry`` once flat.
    TP clips size from original entry qty, not remaining.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The percent stop hit cancels open orders and closes reduce-only,
    latching until flat with nothing pending; take-profit clips stay reduce-only. After
    a restart the stop and take-profit ladder are rebuilt from ``avg_px_open`` and the
    current position quantity; a net position without a strategy record is closed via
    the latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket restore and exit latch.
    """

    def __init__(self, config: MtfChandelierExitScaleBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self.weekly_bar_type = BarType.from_str(f"{config.instrument_id}-{config.weekly_bar_spec}")
        ltf_length = int(config.atr_period)
        htf_length = int(config.htf_atr_period)
        mult = float(config.atr_multiplier)
        self._ltf = _ChandelierExit(atr_period=ltf_length, atr_multiplier=mult, use_close=True)
        self._daily = _ChandelierExit(atr_period=htf_length, atr_multiplier=mult, use_close=True)
        self._weekly = _ChandelierExit(atr_period=htf_length, atr_multiplier=mult, use_close=True)
        self._daily_dir = 0
        self._weekly_dir = 0
        self._entry_price = 0.0
        self._entry_qty = 0.0
        self._stop_price = 0.0
        self._tp1 = self._tp2 = self._tp3 = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = False
        self._pos_side: int = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.daily_bar_type, self.weekly_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._daily_dir = self._daily.update(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            ).direction
        elif data.bar_type == self.weekly_bar_type:
            self._weekly_dir = self._weekly.update(
                high=data.high.as_double(),
                low=data.low.as_double(),
                close=data.close.as_double(),
            ).direction
        elif data.bar_type == self.signal_bar_type:
            self._advance_ltf(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._daily_dir = self._daily.update(
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            ).direction
            return
        if bar.bar_type == self.weekly_bar_type:
            self._weekly_dir = self._weekly.update(
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            ).direction
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._advance_ltf(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_price <= 0.0:
            # Restart: rebuild the stop and take-profit ladder from the actual average fill.
            self._restore_brackets(is_long=is_long)
        stop_hit = in_position and self._stop_breached(high=high, low=low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._pos_side = 0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None:
            return

        if in_position:
            self._take_profits(high=high, low=low, is_long=is_long)

        # Pine: strategy.entry then strategy.close — reverse entries win over CE flatten.
        long_cond = signal.buy and self._daily_dir > 0 and self._weekly_dir > 0
        short_cond = signal.sell and self._daily_dir < 0 and self._weekly_dir < 0
        pending = self._has_pending()
        side = None
        if long_cond and self._pos_side != 1 and not pending and not is_long:
            side = OrderSide.BUY
        elif short_cond and self._pos_side != -1 and not pending and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (side, close)
                self._pos_side = 0
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._enter(side, close)
            return
        if is_long and signal.sell:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pos_side = 0
        elif is_short and signal.buy:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pos_side = 0

    def _advance_ltf(self, bar: Bar, *, trade: bool) -> _CeSignal | None:
        signal = self._ltf.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if self._ltf._atr is None or len(self._ltf._highs) < int(self.config.atr_period):
            return None
        if not trade:
            return None
        return signal

    def _enter(self, side: OrderSide, price: float) -> None:
        if self._open(side, price):
            self._pos_side = 1 if side == OrderSide.BUY else -1

    def _open(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None or float(qty) <= 0.0:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        self._arm_brackets(side, price, float(qty))
        return True

    def _arm_brackets(self, side: OrderSide, anchor: float, qty: float) -> None:
        """Stop and three take-profit levels from ``anchor`` (entry close or avg_px_open)."""
        self._entry_price = anchor
        self._entry_qty = qty
        sl = float(self.config.stop_loss_pct) / 100.0
        tps = (
            float(self.config.take_profit_1_pct) / 100.0,
            float(self.config.take_profit_2_pct) / 100.0,
            float(self.config.take_profit_3_pct) / 100.0,
        )
        if side == OrderSide.BUY:
            self._stop_price = anchor * (1.0 - sl)
            self._tp1, self._tp2, self._tp3 = (anchor * (1.0 + tp) for tp in tps)
        else:
            self._stop_price = anchor * (1.0 + sl)
            self._tp1, self._tp2, self._tp3 = (anchor * (1.0 - tp) for tp in tps)
        self._tp1_done = self._tp2_done = self._tp3_done = False

    def _restore_brackets(self, *, is_long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = self._strategy_entry()
        if entry is None or not positions:
            return
        side = OrderSide.BUY if is_long else OrderSide.SELL
        self._arm_brackets(side, entry, float(positions[0].quantity))
        self._pos_side = 1 if is_long else -1

    def _stop_breached(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profits(self, *, high: float, low: float, is_long: bool) -> None:
        if is_long:
            if not self._tp1_done and high >= self._tp1:
                self._partial_close(float(self.config.take_profit_1_amount_pct))
                self._tp1_done = True
            if not self._tp2_done and high >= self._tp2:
                self._partial_close(float(self.config.take_profit_2_amount_pct))
                self._tp2_done = True
            if not self._tp3_done and high >= self._tp3:
                self._partial_close(float(self.config.take_profit_3_amount_pct))
                self._tp3_done = True
        else:
            if not self._tp1_done and low <= self._tp1:
                self._partial_close(float(self.config.take_profit_1_amount_pct))
                self._tp1_done = True
            if not self._tp2_done and low <= self._tp2:
                self._partial_close(float(self.config.take_profit_2_amount_pct))
                self._tp2_done = True
            if not self._tp3_done and low <= self._tp3:
                self._partial_close(float(self.config.take_profit_3_amount_pct))
                self._tp3_done = True

    def _partial_close(self, amount_pct: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self._entry_qty <= 0.0:
            return
        pos = positions[0]
        remaining = float(pos.quantity)
        raw = min(self._entry_qty * amount_pct / 100.0, remaining)
        assert self.instrument is not None
        try:
            qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if qty is None or float(qty) <= 0.0:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            )
        )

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        for bar_type in (self.signal_bar_type, self.daily_bar_type, self.weekly_bar_type):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._ltf.reset()
        self._daily.reset()
        self._weekly.reset()
        self._daily_dir = self._weekly_dir = 0
        self._entry_price = self._stop_price = self._entry_qty = 0.0
        self._tp1 = self._tp2 = self._tp3 = 0.0
        self._tp1_done = self._tp2_done = self._tp3_done = False
        self._pos_side = 0
        self._exit_pending = False
        self._deferred_entry = None
