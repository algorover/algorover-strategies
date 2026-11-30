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


class BbFullCandleOutsideMidRevertConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 60
    bb_mult: PositiveFloat = 2.0
    entry_distance_bars: PositiveInt = 9
    warmup_days: PositiveInt = 90


class BbFullCandleOutsideMidRevert(Strategy):
    """Full-candle outside Bollinger band mean reversion with mid target.

    FMZ index 5118 (突破波动带交易策略Breakout-Bollinger-Band-Trading-Strategy.md).
    Executable Pine: long when the prior bar is fully below the lower band with a
    bullish body (``high < lBB`` and ``close >= open``), stop entry at signal high,
    stop at signal low, limit exit at the middle band; short symmetric above the
    upper band. Pending orders cancel after ``entry_distance`` bars. Source
    ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; ``bb_length``
    20→60 and ``entry_distance`` 3→9 preserve lookback. Session/intraday filters
    omitted for crypto 24/7. ``order_fraction`` replaces fixed notional sizing.

    Changelog 2026-08-20: include current close in BB, keep signal-bar stop on fill,
    and clear pending stops without wiping active bracket (REAL_BUG).
    """

    def __init__(self, config: BbFullCandleOutsideMidRevertConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._pending_long_stop: float | None = None
        self._pending_short_stop: float | None = None
        self._pending_bars = 0
        self._long_stop = 0.0
        self._short_stop = 0.0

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
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return

        basis, upper, lower = bands
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long:
            if low <= self._long_stop or close >= basis:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_all()
                is_long = False
        elif is_short:
            if high >= self._short_stop or close <= basis:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_all()
                is_short = False

        max_wait = int(self.config.entry_distance_bars)
        if self._pending_long_stop is not None or self._pending_short_stop is not None:
            self._pending_bars += 1
            if self._pending_bars > max_wait:
                self._clear_pending_stops()

        if self._has_pending():
            return

        if not is_long and self._pending_long_stop is not None and high >= self._pending_long_stop:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_all()
            self._enter(OrderSide.BUY, close)
            self._clear_pending_stops()
            return

        if not is_short and self._pending_short_stop is not None and low <= self._pending_short_stop:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_all()
            self._enter(OrderSide.SELL, close)
            self._clear_pending_stops()
            return

        if (
            not is_long
            and not is_short
            and self._pending_long_stop is None
            and self._pending_short_stop is None
        ):
            outside_lower = high < lower and close >= open_
            outside_upper = low > upper and close <= open_
            if outside_lower:
                self._pending_long_stop = high
                self._long_stop = low
                self._pending_bars = 0
            elif outside_upper:
                self._pending_short_stop = low
                self._short_stop = high
                self._pending_bars = 0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        self._closes.append(bar.close.as_double())

    def _clear_pending_stops(self) -> None:
        self._pending_long_stop = None
        self._pending_short_stop = None
        self._pending_bars = 0

    def _clear_all(self) -> None:
        self._clear_pending_stops()
        self._long_stop = 0.0
        self._short_stop = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-full-candle-outside-mid-revert', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-full-candle-outside-mid-revert', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._clear_all()
