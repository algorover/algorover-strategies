from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class _AtrRmaHl2Stop:
    """LunaOwl super-trend variant from FMZ 4537."""

    def __init__(self, atr_length: int, atr_mult: float, rma_length: int) -> None:
        self.atr_length = atr_length
        self.atr_mult = atr_mult
        self.rma_length = rma_length
        self._prev_close: float | None = None
        self._atr_rma: float | None = None
        self._rma_seed: list[float] = []
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._long_stop_prev: float | None = None
        self._short_stop_prev: float | None = None
        self.direction = 1
        self.long_stop_data: float | None = None
        self.short_stop_data: float | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self._prev_close is not None:
            true_range = max(
                true_range,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        scaled_atr = self.atr_mult * true_range

        if self._atr_rma is None:
            self._rma_seed.append(scaled_atr)
            if len(self._rma_seed) < self.rma_length:
                self._prev_close = close
                return None
            self._atr_rma = sum(self._rma_seed) / self.rma_length
        else:
            self._atr_rma = (
                (self._atr_rma * (self.rma_length - 1) + scaled_atr) / self.rma_length
            )

        hl2 = (high + low) / 2.0
        long_stop = hl2 - self._atr_rma
        short_stop = hl2 + self._atr_rma
        long_prev = self._long_stop_prev if self._long_stop_prev is not None else long_stop
        short_prev = self._short_stop_prev if self._short_stop_prev is not None else short_stop
        prev_close = self._prev_close if self._prev_close is not None else close
        if prev_close > long_prev:
            long_stop = max(long_stop, long_prev)
        if prev_close < short_prev:
            short_stop = min(short_stop, short_prev)

        prior_dir = self.direction
        if prior_dir == -1 and close > short_prev:
            self.direction = 1
        elif prior_dir == 1 and close < long_prev:
            self.direction = -1

        self._long_stop = long_stop
        self._short_stop = short_stop
        self._long_stop_prev = long_stop
        self._short_stop_prev = short_stop
        self.long_stop_data = long_stop if self.direction == 1 else None
        self.short_stop_data = short_stop if self.direction == -1 else None
        self._prev_close = close
        return self.direction


class AtrRmaHl2StopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 1
    atr_multiplier: PositiveFloat = 2.618
    atr_rma_length: PositiveInt = 14
    warmup_days: PositiveInt = 30


class AtrRmaHl2StopFlip(Strategy):
    """HL2 ATR-RMA trailing stop direction flip.

    FMZ index 4537 (平滑移动平均止损策略Smooth-Moving-Average-Stop-Loss-Strategy.md).
    ``atr = mult * atr(length)`` with ``length=1``, ``mult=2.618``, smoothed by
    ``rma(atr, 14)``. Long/short stops trail from ``hl2 ± atr_rma``; ``dir`` flips
    on close crossing prior stop bands. Entries mirror Pine ``Long`` /
    ``Short``: long only when ``dir==1`` and ``close > LongStop``; short only
    when ``dir==-1`` and ``close < ShortStop``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-19: gate entries on active stop,
    not ``dir`` alone.
    """

    def __init__(self, config: AtrRmaHl2StopFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trail = _AtrRmaHl2Stop(
            int(config.atr_length),
            float(config.atr_multiplier),
            int(config.atr_rma_length),
        )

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
        direction = self._advance(bar, trade=True)
        if direction is None or self._has_pending():
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_stop = self._trail.long_stop_data
        short_stop = self._trail.short_stop_data
        want_long = direction == 1 and long_stop is not None and close > long_stop
        want_short = direction == -1 and short_stop is not None and close < short_stop
        if want_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif want_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        direction = self._trail.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if direction is None:
            return None
        if not trade:
            return None
        return direction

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

    def _qty(self, price: float):
        assert self.instrument is not None
        equity, gross, reserved = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None), min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None))
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="atr-rma-hl2-stop-flip", error=exc, instrument_id=str(self.config.instrument_id)); return None
        emit_order_sizing_approved(strategy_slug="atr-rma-hl2-stop-flip", instrument_id=str(self.config.instrument_id), context={"quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
