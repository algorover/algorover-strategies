from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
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


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class BtcMomentumTrailStopLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    ema_length: PositiveInt = 20
    atr_length: PositiveInt = 5
    trail_lookback: PositiveInt = 7
    caution_range_atr_mult: PositiveFloat = 1.5
    caution_trail_atr_mult: PositiveFloat = 0.2
    warmup_days: PositiveInt = 180


class BtcMomentumTrailStopLong(Strategy):
    """Weekly EMA regime with ATR ratchet trail stop — long only.

    FMZ index 4797 (比特币动量跟踪止损策略Bitcoin-Momentum-Trailing-Stop-Strategy.md).
    Long when close above weekly EMA(20) and not in caution (range spike or close below
    daily EMA); ratcheting stop from ``highest(low,7) - ATR`` (tightened to 0.2×ATR in
    caution). Exit when close below trail or weekly EMA. Source ``period: 1d`` on
    ``1-DAY-LAST-EXTERNAL`` plus native ``1-WEEK`` HTF bars.
    """

    def __init__(self, config: BtcMomentumTrailStopLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.weekly_bar_type = _derive_bar_type(config.instrument_id, config.weekly_bar_spec)
        self._weekly_ema = ExponentialMovingAverage(int(config.ema_length))
        self._daily_ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._highs: deque[float] = deque(maxlen=int(config.trail_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.trail_lookback))
        self._htf_ema = 0.0
        self._prev_caution = False
        self._trail_stop: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.weekly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.weekly_bar_type:
            self._weekly_ema.update_raw(data.close.as_double())
            if self._weekly_ema.initialized:
                self._htf_ema = float(self._weekly_ema.value)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.weekly_bar_type:
            self._weekly_ema.update_raw(bar.close.as_double())
            if self._weekly_ema.initialized:
                self._htf_ema = float(self._weekly_ema.value)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._daily_ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._highs.append(high)
        self._lows.append(low)

        if (
            self._htf_ema <= 0.0
            or not self._daily_ema.initialized
            or not self._atr.initialized
        ):
            return

        atr_val = float(self._atr.value)
        daily_ema = float(self._daily_ema.value)
        bullish = close > self._htf_ema
        caution = bullish and (
            (max(self._highs, default=high) - low) > atr_val * float(self.config.caution_range_atr_mult)
            or close < daily_ema
        )

        if not trade or self._has_pending():
            self._prev_caution = caution
            return

        was_long = self.portfolio.is_net_long(self.config.instrument_id)

        if not was_long and bullish and not caution:
            self._trail_stop = None
            self._enter(OrderSide.BUY, close)
            was_long = True

        if was_long:
            atr_mult = (
                float(self.config.caution_trail_atr_mult)
                if self._prev_caution
                else 1.0
            )
            temp_stop = max(self._lows, default=low) - atr_val * atr_mult
            if self._trail_stop is None or temp_stop > self._trail_stop:
                self._trail_stop = temp_stop
            if self._trail_stop is not None and (
                close < self._trail_stop or close < self._htf_ema
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_stop = None

        self._prev_caution = caution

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
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-momentum-trail-stop-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-momentum-trail-stop-long",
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
        self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._weekly_ema.reset()
        self._daily_ema.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._htf_ema = 0.0
        self._prev_caution = False
        self._trail_stop = None
