from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "hma-filter-atr-bracket-flip"


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def _pine_hma(values: deque[float], length: int) -> float | None:
    half = max(1, length // 2)
    sqrt_len = max(1, round(sqrt(length)))
    if len(values) < length:
        return None
    raw_series: list[float] = []
    items = list(values)
    for end in range(length, len(items) + 1):
        segment = items[end - length : end]
        seg_deque: deque[float] = deque(segment, maxlen=length)
        wma_half = _wma_last(seg_deque, half)
        wma_full = _wma_last(seg_deque, length)
        if wma_half is None or wma_full is None:
            continue
        raw_series.append(2.0 * wma_half - wma_full)
    if len(raw_series) < sqrt_len:
        return None
    tail = deque(raw_series[-sqrt_len:], maxlen=sqrt_len)
    return _wma_last(tail, sqrt_len)


class HmaFilterAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    signal_hma_length: PositiveInt = 50
    filter_hma_length: PositiveInt = 200
    atr_length: PositiveInt = 14
    stop_loss_factor: PositiveFloat = 2.0
    take_profit_factor: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class HmaFilterAtrBracketFlip(Strategy):
    """Short HMA turn entries filtered by long HMA trend with ATR brackets.

    FMZ index 5666 (霍尔移动平均线过滤策略Hull-Filter-Moving-Average-Strategy.md).
    Enter long when signal HMA turns up while filter HMA is rising; short when
    signal turns down while filter is falling. Brackets at ``sl/tp_factor * ATR``
    (Pine tick formula reduces to factor times ATR in price units).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position, opened only from flat through
    the shared capital-fraction decision with the Runtime exposure snapshot. The
    existing ATR stop/target fixed at entry is kept as the loss exit; a hit cancels
    orders and latches reduce-only closes until actually flat, with no entry on that
    path. After a restart without recorded brackets, the stop/target are rebuilt
    from the actual average fill and the current ATR (or the position is closed
    through the latch while ATR is not ready).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, bracket exit latch
    and restart bracket rebuild.
    """

    def __init__(self, config: HmaFilterAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_factor < 0.01:
            raise ValueError("stop_loss_factor must be at least 0.01")
        self._exit_pending = False
        maxlen = max(int(config.signal_hma_length), int(config.filter_hma_length)) * 3
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_signal_hma: float | None = None
        self._prev_filter_hma: float | None = None
        self._prev_signal = 0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild from the actual average fill.
            average = self._average_fill()
            if average is None or not self._atr.initialized:
                self._exit_pending = True
            else:
                self._set_brackets(entry=average, long=is_long, atr=float(self._atr.value))
        hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if self._exit_pending or hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            in_position = False

        if signals is None or self._has_pending() or in_position:
            return
        atr = float(signals["atr"])
        if signals["enter_long"] and self.config.allow_long:
            self._enter(OrderSide.BUY, close, atr)
        elif signals["enter_short"] and self.config.allow_short:
            self._enter(OrderSide.SELL, close, atr)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if not self.cache.positions_open(instrument_id=self.config.instrument_id):
            self._clear_brackets()
            if self._exit_pending and not self._has_pending():
                self._exit_pending = False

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

    def _average_fill(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _set_brackets(self, *, entry: float, long: bool, atr: float) -> None:
        sl = float(self.config.stop_loss_factor)
        tp = float(self.config.take_profit_factor)
        if long:
            self._stop_price = entry - sl * atr
            self._take_profit_price = entry + tp * atr
        else:
            self._stop_price = entry + sl * atr
            self._take_profit_price = entry - tp * atr

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        signal_hma = _pine_hma(self._closes, int(self.config.signal_hma_length))
        filter_hma = _pine_hma(self._closes, int(self.config.filter_hma_length))
        if signal_hma is None or filter_hma is None or not self._atr.initialized:
            return None

        prev_signal_hma = self._prev_signal_hma
        prev_filter_hma = self._prev_filter_hma
        signal = 0
        if prev_signal_hma is not None:
            if signal_hma > prev_signal_hma:
                signal = 1
            elif signal_hma < prev_signal_hma:
                signal = -1
        trend = 0
        if prev_filter_hma is not None:
            if filter_hma > prev_filter_hma:
                trend = 1
            elif filter_hma < prev_filter_hma:
                trend = -1

        enter_long = enter_short = False
        if trade and prev_signal_hma is not None and prev_filter_hma is not None:
            enter_long = signal == 1 and self._prev_signal != 1 and trend == 1
            enter_short = signal == -1 and self._prev_signal != -1 and trend == -1

        self._prev_signal = signal
        self._prev_signal_hma = signal_hma
        self._prev_filter_hma = filter_hma
        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "atr": float(self._atr.value),
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._set_brackets(entry=price, long=side == OrderSide.BUY, atr=atr)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._prev_signal_hma = None
        self._prev_filter_hma = None
        self._prev_signal = 0
        self._clear_brackets()
        self._exit_pending = False
