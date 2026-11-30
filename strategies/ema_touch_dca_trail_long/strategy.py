from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class EmaTouchDcaTrailLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_periods: tuple[int, ...] = (5, 10, 20, 50, 100, 200)
    touch_pct: PositiveFloat = 1.0
    leg_notional_usd: PositiveFloat = 6.0
    buy_limit_per_ema: PositiveInt = 3000
    atr_length: PositiveInt = 20
    atr_sell_threshold: PositiveFloat = 10.0
    trail_stop_pct: PositiveFloat = 1.0
    profit_target_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 230


class EmaTouchDcaTrailLong(Strategy):
    """Long-only multi-EMA touch DCA with ATR flush, trail stop, and profit target.

    FMZ index 3066 (基于动态止损和目标获利的EMA多次成本加权平均成本策略EMA-Multi-DCA-Strategy-with-Trailing-Stop-Loss-and-Profit-Target.md).
    Executable Pine: independent per-EMA buy counters when close within 1% of each EMA;
    ``qty = investment_per_condition / close``; ``atr(20) > threshold`` closes all; ratcheting
    percent trail and average-entry profit target (Pine ``strategy.exit`` ids mismatched — exits
    implemented from avg entry). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``leg_notional_usd`` approximates Pine fixed-cash legs.
    """

    def __init__(self, config: EmaTouchDcaTrailLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._emas = [ExponentialMovingAverage(period) for period in config.ema_periods]
        self._atr = AverageTrueRange(int(config.atr_length))
        self._buy_counts = {period: 0 for period in config.ema_periods}
        self._trail_stop_price = 0.0
        self._peak_close = 0.0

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._update_indicators(bar)

        if not all(ema.initialized for ema in self._emas) or not self._atr.initialized:
            return

        if float(self._atr.value) > float(self.config.atr_sell_threshold):
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_state()
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._peak_close = max(self._peak_close, close)
            trail_level = self._peak_close * (1.0 - float(self.config.trail_stop_pct) / 100.0)
            self._trail_stop_price = max(self._trail_stop_price, trail_level)
            avg_entry = self._average_entry_price()
            if avg_entry is not None:
                profit_level = avg_entry * (1.0 + float(self.config.profit_target_pct) / 100.0)
                if close >= profit_level or low <= self._trail_stop_price:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._reset_state()
                    return

        tolerance = float(self.config.touch_pct) / 100.0
        for period, ema in zip(self.config.ema_periods, self._emas, strict=True):
            if self._buy_counts[period] >= int(self.config.buy_limit_per_ema):
                continue
            ema_val = float(ema.value)
            lower = ema_val * (1.0 - tolerance)
            upper = ema_val * (1.0 + tolerance)
            if lower <= close <= upper:
                if self._enter_leg(close):
                    self._buy_counts[period] += 1
                    if not is_long:
                        self._peak_close = close
                        self._trail_stop_price = close * (
                            1.0 - float(self.config.trail_stop_pct) / 100.0
                        )

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        for ema in self._emas:
            ema.update_raw(close)
        self._atr.handle_bar(bar)

    def _enter_leg(self, price: float) -> bool:
        assert self.instrument is not None
        raw = float(self.config.leg_notional_usd) / (price * float(self.instrument.multiplier))
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_state(self) -> None:
        self._buy_counts = {period: 0 for period in self.config.ema_periods}
        self._trail_stop_price = 0.0
        self._peak_close = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        for ema in self._emas:
            ema.reset()
        self._atr.reset()
        self._reset_state()
