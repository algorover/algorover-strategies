from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RsiBollingerBandsTpSlStrategyConfig(StrategyConfig, frozen=True):
    """Configure the hourly RSI and Bollinger state-switching strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 6
    rsi_oversold: float = 50.0
    rsi_overbought: float = 50.0
    bollinger_length: PositiveInt = 200
    bollinger_multiplier: PositiveFloat = 2.0
    take_profit_pct: float = 0.0
    stop_loss_pct: float = 0.0
    enable_long: bool = True
    enable_short: bool = True
    trade_size: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9


class RsiBollingerBandsTpSlStrategy(Strategy):
    """Trade the persistent direction selected by simultaneous RSI and band crosses."""

    def __init__(self, config: RsiBollingerBandsTpSlStrategyConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold < 1.0 or config.rsi_overbought < 1.0:
            raise ValueError("RSI thresholds must be at least 1")
        if not 0.0 <= config.take_profit_pct <= 100.0:
            raise ValueError("take_profit_pct must be between 0 and 100")
        if not 0.0 <= config.stop_loss_pct <= 100.0:
            raise ValueError("stop_loss_pct must be between 0 and 100")

        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(
            config.bollinger_length,
            config.bollinger_multiplier,
        )
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_rsi: float | None = None
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi: float | None = None
        self._direction_state = 1
        self._entry_armed = True

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicators(bar)
        if not self.bollinger.initialized or self._rsi is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        current_direction = self._current_direction()
        if current_direction != 0 and self._risk_exit_triggered(
            direction=current_direction,
            entry_price=self._position_entry_price(),
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
        ):
            side = OrderSide.SELL if current_direction > 0 else OrderSide.BUY
            self._submit_market_order(side, self.config.trade_size, reduce_only=True)
            return

        target_direction = self._enabled_target(self._direction_state)
        if target_direction == current_direction:
            self._entry_armed = False
            return
        if target_direction == 0:
            if current_direction != 0:
                side = OrderSide.SELL if current_direction > 0 else OrderSide.BUY
                self._submit_market_order(side, self.config.trade_size, reduce_only=True)
            self._entry_armed = False
            return
        if current_direction == 0 and not self._entry_armed:
            return

        side = OrderSide.BUY if target_direction > 0 else OrderSide.SELL
        quantity = self.config.trade_size * (2.0 if current_direction != 0 else 1.0)
        self._submit_market_order(side, quantity)
        self._entry_armed = False

    def _update_indicators(self, bar: Bar) -> None:
        """Update both indicators and persist the source direction after dual crosses."""
        close = bar.close.as_double()
        previous_close = self._previous_close
        previous_upper = self._previous_upper
        previous_lower = self._previous_lower
        previous_rsi = self._previous_rsi

        self.bollinger.update_raw(close, close, close)
        if previous_close is not None:
            change = close - previous_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))

        if self.bollinger.initialized:
            buy_signal, sell_signal = self._cross_signals(
                previous_close=previous_close,
                previous_lower=previous_lower,
                previous_upper=previous_upper,
                close=close,
                lower=self.bollinger.lower,
                upper=self.bollinger.upper,
                previous_rsi=previous_rsi,
                rsi=self._rsi,
                rsi_oversold=self.config.rsi_oversold,
                rsi_overbought=self.config.rsi_overbought,
            )
            new_direction = self._next_direction(
                current_direction=self._direction_state,
                buy_signal=buy_signal,
                sell_signal=sell_signal,
            )
            if new_direction != self._direction_state:
                self._direction_state = new_direction
                self._entry_armed = True
            self._previous_lower = self.bollinger.lower
            self._previous_upper = self.bollinger.upper

        self._previous_close = close
        self._previous_rsi = self._rsi

    def _update_rsi(self, gain: float, loss: float) -> None:
        """Apply Pine's RMA seed and recurrence to close-to-close changes."""
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.config.rsi_length:
                return
            self._average_gain = sum(self._rsi_seed_gains) / self.config.rsi_length
            self._average_loss = sum(self._rsi_seed_losses) / self.config.rsi_length
        else:
            weight = self.config.rsi_length - 1
            self._average_gain = (
                self._average_gain * weight + gain
            ) / self.config.rsi_length
            self._average_loss = (
                self._average_loss * weight + loss
            ) / self.config.rsi_length
        self._rsi = self._rsi_value(self._average_gain, self._average_loss)

    @staticmethod
    def _rsi_value(average_gain: float, average_loss: float) -> float | None:
        """Return RSI in [0, 100], or None when both smoothed inputs are zero."""
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else None
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    @staticmethod
    def _cross_signals(
        *,
        previous_close: float | None,
        previous_lower: float | None,
        previous_upper: float | None,
        close: float,
        lower: float,
        upper: float,
        previous_rsi: float | None,
        rsi: float | None,
        rsi_oversold: float,
        rsi_overbought: float,
    ) -> tuple[bool, bool]:
        """Return simultaneous Pine crossover and crossunder results as (buy, sell)."""
        if None in (previous_close, previous_lower, previous_upper, previous_rsi, rsi):
            return False, False
        buy_signal = (
            previous_rsi <= rsi_oversold
            and rsi > rsi_oversold
            and previous_close <= previous_lower
            and close > lower
        )
        sell_signal = (
            previous_rsi >= rsi_overbought
            and rsi < rsi_overbought
            and previous_close >= previous_upper
            and close < upper
        )
        return buy_signal, sell_signal

    @staticmethod
    def _next_direction(
        *,
        current_direction: int,
        buy_signal: bool,
        sell_signal: bool,
    ) -> int:
        """Return Pine's persistent long flag as a numeric direction."""
        if buy_signal:
            current_direction = 1
        if sell_signal:
            current_direction = -1
        return current_direction

    def _enabled_target(self, direction_state: int) -> int:
        """Map the persistent signal state through the source direction switches."""
        if self.config.enable_long and self.config.enable_short:
            return direction_state
        if self.config.enable_long:
            return 1 if direction_state > 0 else 0
        if self.config.enable_short:
            return -1 if direction_state < 0 else 0
        return 0

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _position_entry_price(self) -> float | None:
        """Return the first open strategy position's average entry price, if available."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _risk_exit_triggered(
        self,
        *,
        direction: int,
        entry_price: float | None,
        open_price: float,
        high: float,
        low: float,
    ) -> bool:
        """Return whether the completed bar reached the configured TP or SL first."""
        if entry_price is None:
            return False
        return self._bar_exit_reason(
            direction=direction,
            entry_price=entry_price,
            open_price=open_price,
            high=high,
            low=low,
            take_profit_pct=self.config.take_profit_pct,
            stop_loss_pct=self.config.stop_loss_pct,
        ) is not None

    @staticmethod
    def _bar_exit_reason(
        *,
        direction: int,
        entry_price: float,
        open_price: float,
        high: float,
        low: float,
        take_profit_pct: float,
        stop_loss_pct: float,
    ) -> str | None:
        """Return 'tp', 'sl', or None using TradingView's inferred OHLC path."""
        tp = take_profit_pct * 0.01
        sl = stop_loss_pct * 0.01
        if direction > 0:
            take_price = entry_price * (1.0 + tp)
            stop_price = entry_price * (1.0 - sl)
            take_hit = tp > 0.0 and high >= take_price
            stop_hit = sl > 0.0 and low <= stop_price
            high_first = abs(open_price - high) < abs(open_price - low)
            if take_hit and (not stop_hit or high_first):
                return "tp"
            if stop_hit:
                return "sl"
        else:
            take_price = entry_price * (1.0 - tp)
            stop_price = entry_price * (1.0 + sl)
            take_hit = tp > 0.0 and low <= take_price
            stop_hit = sl > 0.0 and high >= stop_price
            low_first = abs(open_price - low) <= abs(open_price - high)
            if take_hit and (not stop_hit or low_first):
                return "tp"
            if stop_hit:
                return "sl"
        return None

    def _submit_market_order(
        self,
        side: OrderSide,
        raw_quantity: float,
        *,
        reduce_only: bool = False,
    ) -> None:
        """Submit one market order after instrument precision normalization."""
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(raw_quantity)
        except ValueError:
            self.log.warning(f"Order quantity is invalid for the instrument: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=reduce_only,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_rsi = None
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi = None
        self._direction_state = 1
        self._entry_armed = True
