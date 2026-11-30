from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-extreme-scalp-oc6qe"


def pine_linreg(values: list[float], offset: int) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    x_sum = sum(range(n))
    y_sum = sum(values)
    xy_sum = sum(i * y for i, y in enumerate(values))
    x2_sum = sum(i * i for i in range(n))
    denom = n * x2_sum - x_sum * x_sum
    slope = 0.0 if denom == 0 else (n * xy_sum - x_sum * y_sum) / denom
    intercept = (y_sum - slope * x_sum) / n
    return intercept + slope * ((n - 1) - offset)


class TvExtremeScalpOc6qeConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    linreg_len: PositiveInt = 14
    offset: int = 1
    gap_ticks: PositiveFloat = 100.0
    take_profit_ticks: PositiveFloat = 300.0
    stop_loss_ticks: PositiveFloat = 100.0
    price_mintick: PositiveFloat = 0.01
    direction: str = "ALL"
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TvExtremeScalpOc6qe(Strategy):
    """LinReg baseline mean reversion with tick-based profit and loss brackets."""

    def __init__(self, config: TvExtremeScalpOc6qeConfig) -> None:
        super().__init__(config)
        if config.direction not in {"ALL", "BUY ONLY", "SELL ONLY"}:
            raise ValueError("direction must be ALL, BUY ONLY, or SELL ONLY")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.linreg_len))
        self._reg: float | None = None
        self._stop_price: float | None = None
        self._tp: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        reg = self._advance(close)
        if reg is None:
            return
        mintick = float(self.config.price_mintick)
        gap = float(self.config.gap_ticks) * mintick
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if (is_long or is_short) and self._stop_price is not None and self._tp is not None:
            if (is_long and (low <= self._stop_price or high >= self._tp)) or (
                is_short and (high >= self._stop_price or low <= self._tp)
            ):
                self._stop_price = self._tp = None
                self._latch_exit(True)
                return
        long_ok = self.config.direction in {"ALL", "BUY ONLY"}
        short_ok = self.config.direction in {"ALL", "SELL ONLY"}
        long_sig = long_ok and close < (reg - gap)
        short_sig = short_ok and close > (reg + gap)
        if self._has_pending() or (not long_sig and not short_sig):
            return
        side = OrderSide.BUY if long_sig else OrderSide.SELL
        in_position = is_long or is_short
        if in_position:
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._enter(side, close):
            tick_tp = float(self.config.take_profit_ticks) * mintick
            tick_sl = float(self.config.stop_loss_ticks) * mintick
            if side == OrderSide.BUY:
                self._tp = close + tick_tp
                self._stop_price = close - tick_sl
            else:
                self._tp = close - tick_tp
                self._stop_price = close + tick_sl

    def _advance(self, close: float) -> float | None:
        self._closes.append(close)
        if len(self._closes) < int(self.config.linreg_len):
            return None
        self._reg = pine_linreg(list(self._closes), int(self.config.offset))
        return self._reg

    def _latch_exit(self, in_position: bool) -> bool:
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

    def _qty(self, price: float):
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity) if self.instrument.min_quantity else None),
                min_notional=(float(self.instrument.min_notional) if self.instrument.min_notional else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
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
