from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BigCandleBodyTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_stop_pct: PositiveFloat = 0.02
    trail_start_pct: PositiveFloat = 0.02
    trail_distance_pct: PositiveFloat = 0.015
    max_total_exposure_fraction: PositiveFloat = 0.30
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30


class BigCandleBodyTrail(Strategy):
    """Big-candle body entries with initial and ratcheting trail stops.

    FMZ index 3309. Executable Pine enters on the largest body versus the prior
    five bars (bullish or bearish direction). RSI spread and EMA(21) are plot-only
    and not wired to ``strategy.entry``. Tick-based stops are converted to entry
    price percentages (``initial_stop_pct`` / ``trail_start_pct`` /
    ``trail_distance_pct``). Source chart period 3h is mapped to 1-HOUR because
    Binance has no 3h kline spec.

    Changelog:
    - 2026-08-14: Review fix; big-body compare uses the latest five prior bars.
    - 2026-08-14: Initial port; 3h→1h TF remap; tick stops → pct defaults.
    """

    def __init__(self, config: BigCandleBodyTrailConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bodies: deque[float] = deque(maxlen=6)
        self._trail_stop_price = 0.0
        self._pending_side: OrderSide | None = None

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
            self._update_body(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bullish, bearish = self._update_body(bar)
        if self._has_pending():
            return

        if self._pending_side is not None:
            self._process_pending_side(close)
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        exited = False
        if is_long or is_short:
            exited = self._apply_trailing_and_stops(close, low, high, is_long)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if exited:
            return

        if bullish and self.config.allow_long:
            if is_short:
                self._close_for_reversal(OrderSide.BUY)
                return
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._trail_stop_price = low * (1.0 - float(self.config.initial_stop_pct) / 100.0)
                self._enter(OrderSide.BUY, close)
        elif bearish and self.config.allow_short:
            if is_long:
                self._close_for_reversal(OrderSide.SELL)
                return
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._trail_stop_price = high * (1.0 + float(self.config.initial_stop_pct) / 100.0)
                self._enter(OrderSide.SELL, close)

    def _update_body(self, bar: Bar) -> tuple[bool, bool]:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        body0 = abs(close - open_px)
        prior = list(self._bodies)
        self._bodies.append(body0)
        if len(prior) < 5:
            return False, False
        bigger = all(body0 > b for b in prior[-5:])
        bullish = bigger and open_px < close
        bearish = bigger and open_px > close
        return bullish, bearish

    def _apply_trailing_and_stops(self, close: float, low: float, high: float, is_long: bool) -> bool:
        entry = self._avg_entry()
        if entry is None:
            return False
        init_pct = float(self.config.initial_stop_pct) / 100.0
        start_pct = float(self.config.trail_start_pct) / 100.0
        dist_pct = float(self.config.trail_distance_pct) / 100.0
        if is_long:
            profit = close - entry
            if profit >= entry * start_pct:
                candidate = close * (1.0 - dist_pct)
                self._trail_stop_price = max(self._trail_stop_price, candidate)
            stop = self._trail_stop_price if self._trail_stop_price > 0.0 else entry * (1.0 - init_pct)
            if low <= stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_stop_price = 0.0
                return True
        else:
            profit = entry - close
            if profit >= entry * start_pct:
                candidate = close * (1.0 + dist_pct)
                if self._trail_stop_price <= 0.0:
                    self._trail_stop_price = candidate
                else:
                    self._trail_stop_price = min(self._trail_stop_price, candidate)
            stop = self._trail_stop_price if self._trail_stop_price > 0.0 else entry * (1.0 + init_pct)
            if high >= stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_stop_price = 0.0
                return True
        return False

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        total_qty = sum(p.quantity.as_double() for p in positions)
        if total_qty == 0.0:
            return None
        return sum(p.avg_px_open * p.quantity.as_double() for p in positions) / total_qty

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _close_for_reversal(self, side: OrderSide) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = side

    def _process_pending_side(self, price: float) -> bool:
        if self._pending_side is None or not self.portfolio.is_flat(self.config.instrument_id):
            return False
        side = self._pending_side
        self._pending_side = None
        self._enter(side, price)
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="big-candle-body-trail",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="big-candle-body-trail",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bodies.clear()
        self._trail_stop_price = 0.0
        self._pending_side = None
