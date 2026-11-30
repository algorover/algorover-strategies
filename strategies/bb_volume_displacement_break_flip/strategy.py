from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbVolumeDisplacementBreakFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 14
    bb_deviations: PositiveFloat = 2.0
    bb_multiplier: PositiveFloat = 1.0
    displacement: PositiveInt = 3
    volume_threshold: PositiveFloat = 1.0
    stop_loss_ratio: PositiveFloat = 1.0
    profit_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30


class BbVolumeDisplacementBreakFlip(Strategy):
    """Bollinger displacement breakout with volume filter and ratio stop.

    FMZ index 5101 (突破与智能反转布林带价格通道策略Breakout-and-Intelligent-Bollinger-Bands-Price-Channel-Strategy.md).
    Five named timeframe blocks in Pine share identical defaults on the chart bar series;
    ported as one channel. Long on ``crossover(close[displacement], lower)`` with volume
    above threshold times SMA(volume); short on upper ``crossunder`` mirror. Stop at
    ``avg_price * (1 - stop/(stop+profit))`` per Pine. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.
    """

    def __init__(self, config: BbVolumeDisplacementBreakFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        length = int(config.bb_length)
        disp = int(config.displacement)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=length + disp + 2)
        self._volumes: deque[float] = deque(maxlen=length)
        self._displaced_closes: deque[float] = deque(maxlen=disp + 2)
        self._prev_displaced: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._stop_price = 0.0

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
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and self._stop_price > 0.0:
            self._refresh_stop_from_position()
            if (is_long or is_short) and low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                is_long = is_short = False

        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._refresh_stop(close)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._refresh_stop(close)

    def _refresh_stop(self, avg_price: float) -> None:
        stop_ratio = float(self.config.stop_loss_ratio)
        profit_ratio = float(self.config.profit_ratio)
        self._stop_price = avg_price * (1.0 - stop_ratio / (stop_ratio + profit_ratio))

    def _refresh_stop_from_position(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            self._refresh_stop(float(positions[0].avg_px_open))

    def _bands(self) -> tuple[float, float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length or len(self._volumes) < length:
            return None
        closes = list(self._closes)[-length:]
        basis = sum(closes) / length
        variance = sum((value - basis) ** 2 for value in closes) / length
        stdev = sqrt(variance)
        band_range = float(self.config.bb_multiplier) * stdev
        upper = basis + float(self.config.bb_deviations) * band_range
        lower = basis - float(self.config.bb_deviations) * band_range
        avg_volume = sum(self._volumes) / length
        return basis, upper, lower, avg_volume

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        disp = int(self.config.displacement)
        self._closes.append(close)
        self._volumes.append(volume)
        if len(self._closes) <= disp:
            return None
        displaced = self._closes[-(disp + 1)]
        self._displaced_closes.append(displaced)

        bands = self._bands()
        if bands is None:
            self._prev_displaced = displaced
            return None
        _basis, upper, lower, avg_volume = bands
        prev_displaced = self._prev_displaced
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        long_sig = short_sig = False
        if (
            trade
            and prev_displaced is not None
            and prev_lower is not None
            and prev_upper is not None
        ):
            volume_ok = volume > float(self.config.volume_threshold) * avg_volume
            long_sig = volume_ok and _crossed_over(
                prev_displaced,
                prev_lower,
                displaced,
                lower,
            )
            short_sig = volume_ok and _crossed_under(
                prev_displaced,
                prev_upper,
                displaced,
                upper,
            )

        self._prev_displaced = displaced
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="bb-volume-displacement-break-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-volume-displacement-break-flip",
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
        self._volumes.clear()
        self._displaced_closes.clear()
        self._prev_displaced = None
        self._prev_lower = None
        self._prev_upper = None
        self._stop_price = 0.0
