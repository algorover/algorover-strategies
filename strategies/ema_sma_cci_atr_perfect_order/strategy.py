from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class EmaSmaCciAtrPerfectOrderConfig(StrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_period: PositiveInt = 21
    atr_multiplier: PositiveFloat = 1.0
    atr_period: PositiveInt = 7
    risk_reward_ratio: PositiveFloat = 1.5
    ema_period: PositiveInt = 45
    sma_mid_period: PositiveInt = 90
    sma_slow_period: PositiveInt = 180
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class EmaSmaCciAtrPerfectOrder(Strategy):
    """Trade CCI sign turns only when three moving averages are perfectly ordered.

    The signal is evaluated from completed five-minute bars. Each entry freezes
    the current middle SMA as its stop and places a target at the configured
    multiple of the close-to-stop distance, matching the Pine source.
    """

    def __init__(self, config: EmaSmaCciAtrPerfectOrderConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=config.sma_slow_period)
        self._true_ranges: deque[float] = deque(maxlen=config.atr_period)
        self._previous_close: float | None = None
        self._previous_cci_nonnegative: bool | None = None
        self._ema: float | None = None
        self._ema_count = 0
        self._magic_trend = 0.0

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal, middle_sma = self._update(bar)
        if signal == 0 or middle_sma is None or self._has_inflight_order():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal > 0 and is_long) or (signal < 0 and is_short):
            return
        if is_long or is_short:
            # Pine strategy.entry reverses the current net position.
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._submit_bracket(
            side=OrderSide.BUY if signal > 0 else OrderSide.SELL,
            close=bar.close.as_double(),
            middle_sma=middle_sma,
        )

    def _update(self, bar: Bar) -> tuple[int, float | None]:
        return self._update_values(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _update_values(self, *, high: float, low: float, close: float) -> tuple[int, float | None]:
        """Consume one bar and return ``(direction, frozen_middle_sma)``.

        Direction is ``1`` for long, ``-1`` for short, and ``0`` for no entry.
        """
        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        self._true_ranges.append(true_range)
        self._previous_close = close
        self._closes.append(close)

        alpha = 2.0 / (self.config.ema_period + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        self._ema_count += 1

        if len(self._true_ranges) == self.config.atr_period:
            atr = sum(self._true_ranges) / self.config.atr_period
            # MagicTrend itself is retained even though entries use only its CCI color turn.
            cci = self._cci()
            if cci is not None:
                if cci >= 0.0:
                    self._magic_trend = max(self._magic_trend, low - atr * self.config.atr_multiplier)
                else:
                    self._magic_trend = min(self._magic_trend, high + atr * self.config.atr_multiplier)

        cci = self._cci()
        if cci is None:
            return 0, None
        cci_nonnegative = cci >= 0.0
        previous_sign = self._previous_cci_nonnegative
        self._previous_cci_nonnegative = cci_nonnegative

        if self._ema_count < self.config.ema_period or len(self._closes) < self.config.sma_slow_period:
            return 0, None
        middle_values = list(self._closes)[-self.config.sma_mid_period :]
        middle_sma = sum(middle_values) / self.config.sma_mid_period
        slow_sma = sum(self._closes) / self.config.sma_slow_period
        assert self._ema is not None
        bullish_order = self._ema > middle_sma > slow_sma
        bearish_order = self._ema < middle_sma < slow_sma
        turned_blue = previous_sign is False and cci_nonnegative
        turned_red = previous_sign is True and not cci_nonnegative
        if bullish_order and turned_blue:
            return 1, middle_sma
        if bearish_order and turned_red:
            return -1, middle_sma
        return 0, middle_sma

    def _cci(self) -> float | None:
        if len(self._closes) < self.config.cci_period:
            return None
        values = list(self._closes)[-self.config.cci_period :]
        mean = sum(values) / self.config.cci_period
        deviation = sum(abs(value - mean) for value in values) / self.config.cci_period
        if deviation == 0.0:
            return None
        return (values[-1] - mean) / (0.015 * deviation)

    def _submit_bracket(self, *, side: OrderSide, close: float, middle_sma: float) -> None:
        """Submit a market entry with linked fixed stop-loss and take-profit orders."""
        assert self.instrument is not None
        risk = close - middle_sma if side == OrderSide.BUY else middle_sma - close
        target = (
            close + risk * self.config.risk_reward_ratio
            if side == OrderSide.BUY
            else close - risk * self.config.risk_reward_ratio
        )
        try:
            order_list = contingent_orders(self).submit_bracket(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=self.instrument.make_qty(self.config.trade_size),
                sl_trigger_price=self.instrument.make_price(middle_sma),
                tp_price=self.instrument.make_price(target),
                tp_post_only=False,
            )
        except ValueError as exc:
            self.log.warning(f"Unable to create source bracket: {exc}")
            return

    def _has_inflight_order(self) -> bool:
        # Accepted protective orders remain open and must not suppress reversals.
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._previous_cci_nonnegative = None
        self._ema = None
        self._ema_count = 0
        self._magic_trend = 0.0
