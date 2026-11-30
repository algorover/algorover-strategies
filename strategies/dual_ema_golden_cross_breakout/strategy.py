from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def source_signal(
    previous_close: float,
    current_close: float,
    previous_short_ema: float,
    previous_long_ema: float,
    current_short_ema: float,
    current_long_ema: float,
) -> int:
    """Return the source order direction: 1 for long, -1 for short, or 0."""
    bullish_ema_cross = (
        previous_short_ema <= previous_long_ema
        and current_short_ema > current_long_ema
    )
    bearish_ema_cross = (
        previous_short_ema >= previous_long_ema
        and current_short_ema < current_long_ema
    )
    close_crossed_above_long_ema = (
        previous_close <= previous_long_ema and current_close > current_long_ema
    )
    long_signal = (
        bullish_ema_cross
        and current_close > current_short_ema
        and current_close > current_long_ema
    ) or close_crossed_above_long_ema
    short_signal = (
        bearish_ema_cross
        and current_close < current_short_ema
        and current_close < current_long_ema
    )

    # The source submits the short entry after the long entry on the same bar.
    if short_signal:
        return -1
    if long_signal:
        return 1
    return 0


def take_profit_reached(
    side: int,
    close: float,
    average_entry_price: float,
    take_profit_pct: float,
) -> bool:
    """Return whether the bar close reaches the source take-profit threshold."""
    fraction = take_profit_pct / 100.0
    if side > 0:
        return close >= average_entry_price * (1.0 + fraction)
    if side < 0:
        return close <= average_entry_price * (1.0 - fraction)
    return False


class DualEmaGoldenCrossBreakoutConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_period: PositiveInt = 26
    long_ema_period: PositiveInt = 200
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 10


class DualEmaGoldenCrossBreakout(Strategy):
    """Trade source-faithful dual-EMA crosses and close-price breakouts.

    The source uses hourly closing prices, fixed one-unit entries, and a 2%
    close-based take profit. Its stop-loss input is retained in the config for
    fidelity but is not referenced by the source. Opposite EMA crosses provide
    the actual exit and reversal behavior.
    """

    def __init__(self, config: DualEmaGoldenCrossBreakoutConfig) -> None:
        super().__init__(config)
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("short_ema_period must be less than long_ema_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_period))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_period))
        self._previous_close: float | None = None
        self._previous_short_ema: float | None = None
        self._previous_long_ema: float | None = None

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
            self._advance_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        signal = self._advance_indicators(close)
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # An opposite signal is both the source stop and the next entry.
        if signal > 0 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY)
            return
        if signal < 0 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL)
            return

        side = 1 if is_long else -1 if is_short else 0
        entry_price = self._average_entry_price()
        if entry_price is not None and take_profit_reached(
            side,
            close,
            entry_price,
            float(self.config.take_profit_pct),
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance_indicators(self, close: float) -> int:
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        if not (self._short_ema.initialized and self._long_ema.initialized):
            return 0

        current_short = float(self._short_ema.value)
        current_long = float(self._long_ema.value)
        signal = 0
        if (
            self._previous_close is not None
            and self._previous_short_ema is not None
            and self._previous_long_ema is not None
        ):
            signal = source_signal(
                self._previous_close,
                close,
                self._previous_short_ema,
                self._previous_long_ema,
                current_short,
                current_long,
            )
        self._previous_close = close
        self._previous_short_ema = current_short
        self._previous_long_ema = current_long
        return signal

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, order_side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._short_ema.reset()
        self._long_ema.reset()
        self._previous_close = None
        self._previous_short_ema = None
        self._previous_long_ema = None
