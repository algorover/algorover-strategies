from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, WeightedMovingAverage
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


class BbWmaAtrMomentumFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 99
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class BbWmaAtrMomentumFlip(Strategy):
    """WMA-filtered Bollinger breakout flip with ATR stop and band exits.

    FMZ index 4935 (Bollinger-Bands-Momentum-Trend-Following-Strategy.md). Executable Pine:
    long when ``close >= upper`` and ``close > WMA(99)``; short when ``close <= lower`` and
    ``close < WMA``; band-opposite exits plus ATR stop from entry. Volume filter defaults
    off and is omitted. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Managed ``order_fraction`` replaces Pine equity-at-risk sizing.
    """

    def __init__(self, config: BbWmaAtrMomentumFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._wma = WeightedMovingAverage(int(config.ma_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._vol_stop = 0.0
        self._stop_distance = 0.0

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            self._refresh_stop_from_position(is_long=is_long, is_short=is_short)

        if is_long and self._vol_stop > 0.0 and low <= self._vol_stop:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_long = False
        elif is_short and self._vol_stop > 0.0 and high >= self._vol_stop:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        if is_long and signals["long_exit"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_long = False
        elif is_short and signals["short_exit"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._vol_stop = 0.0
            is_short = False

        atr = signals["atr"]
        if signals["long_entry"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._stop_distance = float(self.config.atr_stop_mult) * atr
            self._vol_stop = close - self._stop_distance
        elif signals["short_entry"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._stop_distance = float(self.config.atr_stop_mult) * atr
            self._vol_stop = close + self._stop_distance

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._wma.update_raw(close)
        self._atr.update_raw(high, low, close)
        bands = self._bands()
        if bands is None or not self._wma.initialized or not self._atr.initialized:
            return None
        _, upper, lower = bands
        wma = float(self._wma.value)
        atr = float(self._atr.value)
        if not trade:
            return None
        return {
            "atr": atr,
            "long_entry": close >= upper and close > wma,
            "long_exit": close <= lower,
            "short_entry": close <= lower and close < wma,
            "short_exit": close >= upper,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _refresh_stop_from_position(self, *, is_long: bool, is_short: bool) -> None:
        if self._stop_distance <= 0.0:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        self._vol_stop = entry - self._stop_distance if is_long else entry + self._stop_distance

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

    def _qty(self, price: float):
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
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-wma-atr-momentum-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-wma-atr-momentum-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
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
        self._vol_stop = 0.0
        self._stop_distance = 0.0
