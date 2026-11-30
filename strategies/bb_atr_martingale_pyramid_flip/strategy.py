from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._buf: deque[float] = deque(maxlen=length)

    def update(self, value: float) -> float | None:
        self._buf.append(value)
        if len(self._buf) < self.length:
            return None
        n = self.length
        num = sum((i + 1) * v for i, v in enumerate(self._buf))
        den = n * (n + 1) / 2.0
        return num / den

    def reset(self) -> None:
        self._buf.clear()


class BbAtrMartingalePyramidFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 26
    bb_std_length: PositiveInt = 26
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 26
    add_atr_mult: PositiveFloat = 2.0
    exit_atr_mult: PositiveFloat = 2.0
    add_multiplier: PositiveFloat = 1.0
    max_adds: PositiveInt = 4
    use_mid_entry: bool = False
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30


class BbAtrMartingalePyramidFlip(Strategy):
    """Bollinger cross entries with ATR martingale adds and ATR average take-profit.

    FMZ index 4514 (布林马丁测试版V14.md). MyLanguage: long on ``CROSS(CLOSE, BOTTOM)``
    when ``BLD=0`` or ``CROSS(CLOSE, MID)`` when ``BLD=1``; short on
    ``CROSS(BOTTOM, CLOSE)`` / ``CROSS(MID, CLOSE)``. After the last same-side
    entry, add ``XX * current volume`` when price moves ``CJ * ATR`` against the
    last fill (``TRADE_AGAIN(FB)`` caps adds). Close the full side when close
    exceeds average entry by ``CJ2 * ATR``. Absolute-lot partial exits
    (``SP(0.001)`` / ``BP(0.001)`` when volume >= 0.008) are omitted.
    Netting OMS replaces hedge dual inventory. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. First leg ``instrument.min_quantity`` (source
    ``TC=0.001`` on BTC); adds ``XX*BKVOL`` (1×).
    Changelog 2026-08-19: ``min_quantity`` per symbol, not fixed 0.001.
    """

    def __init__(self, config: BbAtrMartingalePyramidFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        window = max(int(config.bb_length), int(config.bb_std_length)) + 2
        self._closes: deque[float] = deque(maxlen=window)
        self._atr_wma = _Wma(int(config.atr_length))
        self._prev_close: float | None = None
        self._prev_mid: float | None = None
        self._prev_bottom: float | None = None
        self._last_entry_price = 0.0
        self._add_count = 0
        self._last_was_buy = False
        self._last_was_sell = False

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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        close, atr, long_cross, short_cross = state
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        avg = self._average_entry_price()
        exit_dist = atr * float(self.config.exit_atr_mult)
        if is_long and avg is not None and close > avg + exit_dist:
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_cycle()
            is_long = False
        elif is_short and avg is not None and close < avg - exit_dist:
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_cycle()
            is_short = False
        if self._has_pending():
            return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        flat = not is_long and not is_short
        if flat and long_cross and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
            self._last_entry_price = close
            self._add_count = 0
            self._last_was_buy = True
            self._last_was_sell = False
            return
        if flat and short_cross and self.config.allow_short:
            self._enter(OrderSide.SELL, close)
            self._last_entry_price = close
            self._add_count = 0
            self._last_was_buy = False
            self._last_was_sell = True
            return
        add_dist = atr * float(self.config.add_atr_mult)
        max_adds = int(self.config.max_adds)
        if (
            is_long
            and self._last_was_buy
            and self._add_count < max_adds
            and self._last_entry_price > 0.0
            and close < self._last_entry_price - add_dist
        ):
            if self._enter_add(OrderSide.BUY, close):
                self._last_entry_price = close
                self._add_count += 1
        elif (
            is_short
            and self._last_was_sell
            and self._add_count < max_adds
            and self._last_entry_price > 0.0
            and close > self._last_entry_price + add_dist
        ):
            if self._enter_add(OrderSide.SELL, close):
                self._last_entry_price = close
                self._add_count += 1

    def _bands(self) -> tuple[float, float, float] | None:
        n = int(self.config.bb_length)
        m = int(self.config.bb_std_length)
        if len(self._closes) < max(n, m):
            return None
        closes = list(self._closes)
        mid = sum(closes[-n:]) / n
        std_window = closes[-m:]
        mean = sum(std_window) / m
        var = sum((v - mean) ** 2 for v in std_window) / m
        dev = float(self.config.bb_mult) * sqrt(var)
        return mid, mid + dev, mid - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        atr = self._atr_wma.update(tr)
        self._closes.append(close)
        bands = self._bands()
        prev_close = self._prev_close
        prev_mid = self._prev_mid
        prev_bottom = self._prev_bottom
        self._prev_close = close
        if bands is None or atr is None:
            return None
        mid, _upper, bottom = bands
        self._prev_mid = mid
        self._prev_bottom = bottom
        if prev_close is None or prev_mid is None or prev_bottom is None:
            return None
        cross_up_bottom = prev_close <= prev_bottom and close > bottom
        cross_dn_bottom = prev_close >= prev_bottom and close < bottom
        cross_up_mid = prev_close <= prev_mid and close > mid
        cross_dn_mid = prev_close >= prev_mid and close < mid
        if self.config.use_mid_entry:
            long_cross = cross_up_mid
            short_cross = cross_dn_mid
        else:
            long_cross = cross_up_bottom
            short_cross = cross_dn_bottom
        if not trade:
            return None
        return close, atr, long_cross, short_cross

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_cycle(self) -> None:
        self._last_entry_price = 0.0
        self._add_count = 0
        self._last_was_buy = False
        self._last_was_sell = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _managed_qty(self, price: float, multiplier: float = 1.0):
        # 初始腿和金字塔加仓都显式计入已成交与预留开仓敞口。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved, strategy_size_multiplier=multiplier)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bb-atr-martingale-pyramid-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="bb-atr-martingale-pyramid-flip", instrument_id=str(self.config.instrument_id), context={"strategy_size_multiplier": multiplier, "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._managed_qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _enter_add(self, side: OrderSide, price: float) -> bool:
        qty = self._managed_qty(price, float(self.config.add_multiplier))
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr_wma.reset()
        self._prev_close = None
        self._prev_mid = None
        self._prev_bottom = None
        self._reset_cycle()
