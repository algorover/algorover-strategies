from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "dynamic-ma-atr-channel-trend-long"


def _stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill; an unknown entry price fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)


class DynamicMaAtrChannelTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_length: PositiveInt = 200
    smoother_length: PositiveInt = 5
    price_sma_length: PositiveInt = 3
    trend_ema_length: PositiveInt = 3
    atr_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 0.5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DynamicMaAtrChannelTrendLong(Strategy):
    """Dynamic highest/lowest EMA channel with ATR bands; long-only trend crosses.

    FMZ index 4125 (Trend-Following-Long-Only-Strategy.md). Pine ``crossover(trend, 0)``
    long entry and ``crossunder(trend, 0)`` close. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``warmup_days`` covers 200-bar lookback on daily bars.

    Managed runtime: one long position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. A ``stop_loss_pct`` stop from the
    actual average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DynamicMaAtrChannelTrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.lookback_length)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._price_sma = SimpleMovingAverage(int(config.price_sma_length))
        self._low_ema = ExponentialMovingAverage(int(config.smoother_length))
        self._high_ema = ExponentialMovingAverage(int(config.smoother_length))
        self._trend_ema = ExponentialMovingAverage(int(config.trend_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_trend_ema: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._latch_risk_exit()
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()

        if signals["sell"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif signals["buy"] and not is_long:
            self._enter(close)

    def _latch_risk_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_trend = self._prev_trend_ema

        self._highs.append(high)
        self._lows.append(low)
        self._price_sma.update_raw(close)
        self._atr.update_raw(high, low, close)

        lookback = int(self.config.lookback_length)
        if len(self._highs) < lookback or not self._price_sma.initialized or not self._atr.initialized:
            return None

        low_min = min(self._lows)
        high_max = max(self._highs)
        low_smooth = self._low_ema.update_raw(low_min)
        high_smooth = self._high_ema.update_raw(high_max)
        if low_smooth is None or high_smooth is None:
            return None
        if not self._low_ema.initialized or not self._high_ema.initialized:
            return None

        center = (float(high_smooth) + float(low_smooth)) * 0.5
        vola = float(self._atr.value) * float(self.config.atr_multiplier)
        upper = center + vola
        lower = center - vola
        price = float(self._price_sma.value)
        raw_trend = 1.0 if price > upper else (-1.0 if price < lower else 0.0)
        trend_val = self._trend_ema.update_raw(raw_trend)
        if trend_val is None or not self._trend_ema.initialized:
            return None

        trend = float(trend_val)
        buy = sell = False
        if trade and prev_trend is not None:
            buy = crossed_over(prev_trend, 0.0, trend, 0.0)
            sell = crossed_under(prev_trend, 0.0, trend, 0.0)

        self._prev_trend_ema = trend
        if not trade:
            return None
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._price_sma.reset()
        self._low_ema.reset()
        self._high_ema.reset()
        self._trend_ema.reset()
        self._atr.reset()
        self._prev_trend_ema = None
