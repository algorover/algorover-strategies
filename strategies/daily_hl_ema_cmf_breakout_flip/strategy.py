from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DailyHlEmaCmfBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ema_length: PositiveInt = 24
    cmf_length: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.58
    warmup_days: PositiveInt = 30


class DailyHlEmaCmfBreakoutFlip(Strategy):
    """Prior-day high/low breakout with EMA trend and CMF filter.

    FMZ index 4711 (日线高低点结合多时框EMA趋势量化交易策略-Multi-Timeframe-EMA-Trend-Strategy-with-Daily-High-Low-Breakout-System.md).
    Long on high crossing prior daily high with close above EMA(24) and positive CMF(20);
    short on low crossing prior daily low with close below EMA and negative CMF; exit on
    EMA cross. Plot-only 200 EMA lines omitted. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL`` with daily composite levels. Managed capital fractions replace source sizing.
    """

    def __init__(self, config: DailyHlEmaCmfBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type, self.daily_composite_bar_type = self._resolve_daily_bar_type()
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        cmf_len = int(config.cmf_length)
        self._cmf_ads: deque[float] = deque(maxlen=cmf_len)
        self._cmf_vols: deque[float] = deque(maxlen=cmf_len)
        self._prev_daily_high: float | None = None
        self._prev_daily_low: float | None = None
        self._current_daily_high = 0.0
        self._current_daily_low = 0.0
        self._prev_bar_high: float | None = None
        self._prev_bar_low: float | None = None

    def _resolve_daily_bar_type(self) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{self.config.daily_bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None
        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        target = str(requested).rsplit("-", 1)[0] + "-INTERNAL"
        composite = BarType.from_str(f"{target}@{source_prefix}-{source_origin}")
        return composite.standard(), composite

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        aggregated: list[BarType] = []
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.daily_composite_bar_type is None:
            self.request_bars(self.daily_bar_type, start=start)
            self.subscribe_bars(self.daily_bar_type)
        else:
            aggregated.append(self.daily_composite_bar_type)
            self.subscribe_bars(self.daily_composite_bar_type)
            self.request_aggregated_bars(aggregated, start=start)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if self._is_daily_bar(data):
            self._roll_daily_levels(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if self._is_daily_bar(bar):
            self._roll_daily_levels(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._advance(bar, trade=True)

    def _is_daily_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.daily_bar_type:
            return True
        return self.daily_composite_bar_type is not None and bar.bar_type == self.daily_composite_bar_type

    def _roll_daily_levels(self, bar: Bar) -> None:
        if self._current_daily_high > 0.0 and self._current_daily_low > 0.0:
            self._prev_daily_high = self._current_daily_high
            self._prev_daily_low = self._current_daily_low
        self._current_daily_high = bar.high.as_double()
        self._current_daily_low = bar.low.as_double()

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._ema.update_raw(close)
        cmf = self._calc_cmf(high, low, close, volume)

        prev_high = self._prev_daily_high
        prev_low = self._prev_daily_low
        prev_bar_high = self._prev_bar_high
        prev_bar_low = self._prev_bar_low

        long_cross = (
            prev_high is not None
            and prev_bar_high is not None
            and prev_bar_high <= prev_high
            and high > prev_high
        )
        short_cross = (
            prev_low is not None
            and prev_bar_low is not None
            and prev_bar_low >= prev_low
            and low < prev_low
        )

        ema_val = float(self._ema.value) if self._ema.initialized else close
        long_sig = long_cross and close > ema_val and cmf > 0.0
        short_sig = short_cross and close < ema_val and cmf < 0.0

        if trade and self._ema.initialized and not self._has_pending():
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)

            if is_long and close < ema_val:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if is_short and close > ema_val:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False

            if long_sig and not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.BUY, close)
            elif short_sig and not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._enter(OrderSide.SELL, close)

        self._prev_bar_high = high
        self._prev_bar_low = low

        if not self._ema.initialized:
            return None
        return {"ema": ema_val, "cmf": cmf}

    def _calc_cmf(self, high: float, low: float, close: float, volume: float) -> float:
        if (close == high and close == low) or high == low:
            ad = 0.0
        else:
            ad = (2.0 * close - low - high) / (high - low) * volume
        self._cmf_ads.append(ad)
        self._cmf_vols.append(volume)
        if len(self._cmf_ads) < int(self.config.cmf_length):
            return 0.0
        vol_sum = sum(self._cmf_vols)
        if vol_sum == 0.0:
            return 0.0
        return sum(self._cmf_ads) / vol_sum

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
                strategy_slug="daily-hl-ema-cmf-breakout-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="daily-hl-ema-cmf-breakout-flip", instrument_id=str(self.config.instrument_id),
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
        if self.daily_composite_bar_type is not None:
            self.unsubscribe_bars(self.daily_composite_bar_type)
        elif self.daily_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._cmf_ads.clear()
        self._cmf_vols.clear()
        self._prev_daily_high = None
        self._prev_daily_low = None
        self._current_daily_high = 0.0
        self._current_daily_low = 0.0
        self._prev_bar_high = None
        self._prev_bar_low = None
