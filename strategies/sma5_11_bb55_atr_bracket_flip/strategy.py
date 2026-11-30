from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma5-11-bb55-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class Sma511Bb55AtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast_length: PositiveInt = 5
    ma_mid_length: PositiveInt = 11
    ma_slow_length: PositiveInt = 55
    bb_length: PositiveInt = 22
    bb_mult: PositiveFloat = 1.5
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    fill_stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma511Bb55AtrBracketFlip(Strategy):
    """SMA5/11 cross with MA55 and BB filter, signal close and ATR brackets.

    FMZ index 4319 (多重移动平均线与布林带交叉期权量化交易策略-
    Multi-Moving-Average-and-Bollinger-Bands-Crossover-Options-Quantitative-Trading-Strategy.md).
    Long on ``crossover(ma5, ma11)`` with ``close > ma55`` and ``close < lowerBB``; short
    mirrored above upper band. Close long on ``crossunder(close, ma5)`` or ``close < ma55``;
    close short on ``crossover(close, ma5)`` or ``close > ma55``. ``strategy.exit`` refreshes
    stop/limit at ``close ± ATR(14) * {1.5, 3.0}`` each bar. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``.

    Changelog 2026-08-19: same-bar Pine order — ``strategy.entry`` before
    ``strategy.close`` (not close-then-entry).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). An
    exit or opposite entry closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. The source ATR brackets are
    re-anchored on every close and do not bound the loss from the fill, so V3 adds
    ``fill_stop_loss_pct`` from the actual average entry (also after a restart). Any
    risk exit latches (cancel orders, keep closing reduce-only) until flat with nothing
    pending; a position without a strategy record is closed.
    """

    def __init__(self, config: Sma511Bb55AtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ma_fast_length >= config.ma_mid_length:
            raise ValueError("ma_fast_length must be less than ma_mid_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.fill_stop_loss_pct <= 99.99:
            raise ValueError("fill_stop_loss_pct must be between 0.1 and 99.99")
        if config.atr_stop_mult < 0.01:
            raise ValueError("atr_stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._ma5 = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma11 = SimpleMovingAverage(int(config.ma_mid_length))
        self._ma55 = SimpleMovingAverage(int(config.ma_slow_length))
        self._bb_basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_ma5: float | None = None
        self._prev_ma11: float | None = None
        self._prev_close: float | None = None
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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        state = self._advance(bar, trade=True)
        if state is None:
            return None
        long_entry, short_entry, close_long, close_short = state
        return {"long": long_entry, "short": short_entry,
                "exit_long": close_long, "exit_short": close_short}

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_ma5 = self._prev_ma5
        prev_ma11 = self._prev_ma11
        prev_close = self._prev_close

        self._ma5.update_raw(close)
        self._ma11.update_raw(close)
        self._ma55.update_raw(close)
        self._bb_basis.update_raw(close)
        self._closes.append(close)
        self._atr.update(high, low, close)

        if not (
            self._ma5.initialized
            and self._ma11.initialized
            and self._ma55.initialized
            and self._bb_basis.initialized
            and self._atr.value is not None
        ):
            return None

        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None:
            return None

        ma5 = float(self._ma5.value)
        ma11 = float(self._ma11.value)
        ma55 = float(self._ma55.value)
        basis = float(self._bb_basis.value)
        dev = float(self.config.bb_mult) * stdev
        lower = basis - dev
        upper = basis + dev

        long_entry = short_entry = close_long = close_short = False
        if trade and prev_ma5 is not None and prev_ma11 is not None and prev_close is not None:
            long_entry = (
                _crossed_over(prev_ma5, prev_ma11, ma5, ma11)
                and close > ma55
                and close < lower
            )
            short_entry = (
                _crossed_under(prev_ma5, prev_ma11, ma5, ma11)
                and close < ma55
                and close > upper
            )
            close_long = _crossed_under(prev_close, prev_ma5, close, ma5) or close < ma55
            close_short = _crossed_over(prev_close, prev_ma5, close, ma5) or close > ma55

        self._prev_ma5 = ma5
        self._prev_ma11 = ma11
        self._prev_close = close
        return long_entry, short_entry, close_long, close_short

    def _refresh_brackets(self, close: float, atr_val: float, *, long: bool) -> None:
        stop_dist = atr_val * float(self.config.atr_stop_mult)
        take_dist = atr_val * float(self.config.atr_take_mult)
        if long:
            self._stop_price = close - stop_dist
            self._take_profit_price = close + take_dist
        else:
            self._stop_price = close + stop_dist
            self._take_profit_price = close - take_dist

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 fill stop, then the source ATR bracket from the previous close; refresh after.

        Restart-safe: the fill stop needs no local state; missing bracket state only skips
        the source bracket until it is refreshed from this bar.
        """
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        fill = float(self.config.fill_stop_loss_pct)
        if is_long and low * 100.0 <= entry * (100.0 - fill):
            return True
        if not is_long and high * 100.0 >= entry * (100.0 + fill):
            return True
        if self._stop_price > 0.0:
            if is_long:
                hit = low <= self._stop_price or high >= self._take_profit_price
            else:
                hit = high >= self._stop_price or low <= self._take_profit_price
            if hit:
                self._clear_brackets()
                return True
        if self._atr.value is not None:
            self._refresh_brackets(bar.close.as_double(), float(self._atr.value), long=is_long)
        return False

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        if self._atr.value is not None:
            self._refresh_brackets(price, float(self._atr.value), long=side == OrderSide.BUY)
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
        self._ma5.reset()
        self._ma11.reset()
        self._ma55.reset()
        self._bb_basis.reset()
        self._closes.clear()
        self._atr.reset()
        self._prev_ma5 = None
        self._prev_ma11 = None
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
