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


class BbNoroBodyExitBreakoutConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    mult: PositiveFloat = 2.0
    body_ema_length: PositiveInt = 30
    max_pyramid_legs: PositiveInt = 5
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbNoroBodyExitBreakout(Strategy):
    """OHLC4 Bollinger breakout with body EMA exit and pyramiding.

    FMZ index 3358 (Bollinger-Breakout-Strategy.md). Pine: long when
    ``close <= lower``; short when ``close >= upper``; ``close_all`` when
    ``(long and close > open) or (short and close < open and body > abody/2)``.
    Bands use ``ohlc4`` source; ``pyramiding=5``. Source ``period: 30m`` →
    ``30-MINUTE-LAST-EXTERNAL``.

    2026-08-14: evaluate exit after same-bar entries so a fresh long on a
    bullish bar can ``close_all`` like Pine (``and`` binds tighter than ``or``).
    """

    def __init__(self, config: BbNoroBodyExitBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources: deque[float] = deque(maxlen=int(config.length))
        self._body_ema: float | None = None
        self._leg_count = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        up_signal, dn_signal, bullish, bearish, body_filter = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._has_pending():
            return

        entered_long = False
        entered_short = False

        if up_signal and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._leg_count = 0
                is_short = False
            if self._leg_count < int(self.config.max_pyramid_legs):
                if self._enter(OrderSide.BUY, close):
                    self._leg_count += 1
                    entered_long = True
        elif dn_signal and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._leg_count = 0
                is_long = False
            if self._leg_count < int(self.config.max_pyramid_legs):
                if self._enter(OrderSide.SELL, close):
                    self._leg_count += 1
                    entered_short = True

        effective_long = is_long or entered_long
        effective_short = is_short or entered_short
        exit_now = (effective_long and bullish) or (
            effective_short and bearish and body_filter
        )
        if exit_now and (effective_long or effective_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._leg_count = 0

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.length)
        if len(self._sources) < length:
            return None
        window = list(self._sources)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.mult) * sqrt(var)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (open_px + high + low + close) / 4.0
        self._sources.append(ohlc4)
        body = abs(close - open_px)
        alpha = 2.0 / (int(self.config.body_ema_length) + 1)
        if self._body_ema is None:
            self._body_ema = body
        else:
            self._body_ema = alpha * body + (1.0 - alpha) * self._body_ema

        bands = self._bands()
        if bands is None or self._body_ema is None:
            return None

        _, upper, lower = bands
        up_signal = close <= lower
        dn_signal = close >= upper
        if not trade:
            return None

        bullish = close > open_px
        bearish = close < open_px
        body_filter = body > self._body_ema / 2.0
        return up_signal, dn_signal, bullish, bearish, body_filter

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
        return True

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-noro-body-exit-breakout', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-noro-body-exit-breakout', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._body_ema = None
        self._leg_count = 0
