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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbGridLevelCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    grid_distance_pct: PositiveFloat = 1.0
    grid_size: PositiveInt = 4
    warmup_days: PositiveInt = 60


class BbGridLevelCrossFlip(Strategy):
    """BB-offset grid level cross entries without explicit exits.

    FMZ index 5235 (Adaptive-Bollinger-Bands-Grid-Trading-Strategy-with-Dynamic-Level-Adjustment.md).
    Computes ``grid_size`` long levels above the lower band and short levels below the
    upper band spaced by ``grid_distance_pct``; each crossover or crossunder triggers
    an additive market entry. Pine has no ``strategy.close`` exits. Source ``period: 1d``
    maps to ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbGridLevelCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._prev_close: float | None = None
        self._prev_long_levels: list[float] | None = None
        self._prev_short_levels: list[float] | None = None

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
        if self._has_pending():
            return

        prior_close = self._prev_close
        prior_long = self._prev_long_levels
        prior_short = self._prev_short_levels
        state = self._advance(bar, trade=True)
        if state is None or prior_close is None or prior_long is None or prior_short is None:
            return

        close = bar.close.as_double()
        long_levels, short_levels = state
        extra_reserved = 0.0
        for index, level in enumerate(long_levels):
            if _crossed_over(prior_close, prior_long[index], close, level):
                filled = self._open(OrderSide.BUY, close, extra_reserved=extra_reserved)
                if filled is not None:
                    extra_reserved += filled
        for index, level in enumerate(short_levels):
            if _crossed_under(prior_close, prior_short[index], close, level):
                filled = self._open(OrderSide.SELL, close, extra_reserved=extra_reserved)
                if filled is not None:
                    extra_reserved += filled

    def _grid_levels(self, upper: float, lower: float) -> tuple[list[float], list[float]]:
        spacing = float(self.config.grid_distance_pct) / 100.0
        size = int(self.config.grid_size)
        long_levels = [lower * (1.0 + spacing * (index + 1)) for index in range(size)]
        short_levels = [upper * (1.0 - spacing * (index + 1)) for index in range(size)]
        return long_levels, short_levels

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[list[float], list[float]] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        _, upper, lower = bands
        long_levels, short_levels = self._grid_levels(upper, lower)
        if trade:
            self._prev_close = close
            self._prev_long_levels = long_levels
            self._prev_short_levels = short_levels
        else:
            self._prev_close = close
            self._prev_long_levels = long_levels
            self._prev_short_levels = short_levels
        return long_levels, short_levels

    def _open(self, side: OrderSide, price: float, *, extra_reserved: float = 0.0) -> float | None:
        result = self._qty(price, extra_reserved=extra_reserved)
        if result is None:
            return None
        quantity, actual_notional = result
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return actual_notional

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, extra_reserved: float = 0.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        # extra_reserved 计入同 bar 已经提交、快照尚未看见的开仓名义。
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
                reserved_open_order_exposure=reserved + float(extra_reserved),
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
            emit_order_sizing_rejection(strategy_slug='bb-grid-level-cross-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-grid-level-cross-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity, float(minimums.actual_notional)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_long_levels = None
        self._prev_short_levels = None
