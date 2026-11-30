from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SslChannelAtrMoneyManagementConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 16
    atr_period: PositiveInt = 14
    atr_stop_factor: PositiveFloat = 1.5
    atr_target_factor: PositiveFloat = 1.0
    two_digit: bool = False
    use_money_management: bool = True
    position_size: PositiveFloat = 1000.0
    risk_fraction: PositiveFloat = 0.01
    warmup_days: PositiveInt = 2


class SslChannelAtrMoneyManagement(Strategy):
    """Trade SSL direction flips with fixed ATR stop and target levels.

    The SSL state becomes positive above the high-price SMA, negative below the
    low-price SMA, and otherwise retains its prior value. Position sizing follows
    the source strategy's fixed-risk calculation when money management is enabled.
    """

    def __init__(self, config: SslChannelAtrMoneyManagementConfig) -> None:
        super().__init__(config)
        if config.risk_fraction > 1.0:
            raise ValueError("risk_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_high = SimpleMovingAverage(int(config.ssl_period))
        self._sma_low = SimpleMovingAverage(int(config.ssl_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._ssl_state = 0
        self._stop_price: float | None = None
        self._target_price: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_touched(bar, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_levels()
            is_long = False
            is_short = False

        long_signal, short_signal = self._advance(bar)
        if self._has_pending() or not self._atr.initialized:
            return

        close = bar.close.as_double()
        atr = float(self._atr.value)
        if long_signal and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close, atr)
            self._set_exit_levels(OrderSide.BUY, close, atr)
        elif short_signal and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close, atr)
            self._set_exit_levels(OrderSide.SELL, close, atr)

    def _advance_values(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        previous_state = self._ssl_state
        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)
        if not self._sma_high.initialized or not self._sma_low.initialized:
            return False, False

        if close > float(self._sma_high.value):
            self._ssl_state = 1
        elif close < float(self._sma_low.value):
            self._ssl_state = -1

        return (
            self._ssl_state > 0 and previous_state < 0,
            self._ssl_state < 0 and previous_state > 0,
        )

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        self._atr.handle_bar(bar)
        return self._advance_values(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _set_exit_levels(self, side: OrderSide, close: float, atr: float) -> None:
        stop_distance = atr * float(self.config.atr_stop_factor)
        target_distance = atr * float(self.config.atr_target_factor)
        if side == OrderSide.BUY:
            self._stop_price = close - stop_distance
            self._target_price = close + target_distance
        else:
            self._stop_price = close + stop_distance
            self._target_price = close - target_distance

    def _exit_touched(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if self._stop_price is None or self._target_price is None:
            return False
        low = bar.low.as_double()
        high = bar.high.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._target_price
        if is_short:
            return high >= self._stop_price or low <= self._target_price
        return False

    def _risk_quantity(self, balance: float, atr: float, point_value: float) -> float:
        if not self.config.use_money_management:
            return float(self.config.position_size)
        risk_pips = atr * 10000.0 * float(self.config.atr_stop_factor)
        if self.config.two_digit:
            risk_pips /= 100.0
        risk_value = balance * float(self.config.risk_fraction)
        return risk_value / point_value / risk_pips * 10000.0

    def _quantity(self, atr: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = self._risk_quantity(
            balance.as_double(),
            atr,
            float(self.instrument.multiplier),
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        del close
        quantity = self._quantity(atr)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _clear_exit_levels(self) -> None:
        self._stop_price = None
        self._target_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_high.reset()
        self._sma_low.reset()
        self._atr.reset()
        self._ssl_state = 0
        self._clear_exit_levels()
