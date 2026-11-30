from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _signal_from_rsi(previous: float | None, current: float | None) -> int:
    """Return 1 for the source long signal, -1 for short, or 0 for no signal."""
    if previous is None or current is None:
        return 0
    if current < 20.0 and previous > current:
        return 1
    if current > 80.0 and previous < current:
        return -1
    return 0


def _bracket_prices(
    side: OrderSide,
    reference_price: float,
    tick_size: float,
    reward_ticks: int,
    risk_ticks: int,
) -> tuple[float, float]:
    """Return take-profit and stop-loss prices for the source tick distances."""
    reward = reward_ticks * tick_size
    risk = risk_ticks * tick_size
    if side == OrderSide.BUY:
        return reference_price + reward, reference_price - risk
    return reference_price - reward, reference_price + risk


class RsiImprovedStrategyConfig(StrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reward_ticks: PositiveInt = 1600
    risk_ticks: PositiveInt = 1600
    rsi_length: PositiveInt = 5
    oversold_input: PositiveFloat = 30.0
    overbought_input: PositiveFloat = 70.0
    ema_period: PositiveInt = 200
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 3
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class RsiImprovedStrategy(Strategy):
    """Trade the active RSI rules from FMZ strategy 430596.

    The source declares threshold and EMA inputs but its live order conditions
    use fixed RSI levels of 20 and 80 without an EMA filter. Those inactive
    inputs remain in the config so the FMZ defaults are represented exactly.
    Profit and loss distances are converted from source ticks with the traded
    instrument's tick size.
    """

    def __init__(self, config: RsiImprovedStrategyConfig) -> None:
        super().__init__(config)
        if config.oversold_input >= config.overbought_input:
            raise ValueError("oversold_input must be less than overbought_input")

        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._previous_rsi: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        previous, current = self._advance(bar)
        signal = _signal_from_rsi(previous, current)
        if signal == 1:
            self._submit_bracket(OrderSide.BUY, bar.close.as_double())
        elif signal == -1:
            self._submit_bracket(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[float | None, float | None]:
        """Update RSI and return the previous and current initialized values."""
        self.rsi.update_raw(bar.close.as_double())
        if not self.rsi.initialized:
            return self._previous_rsi, None
        current = float(self.rsi.value)
        previous = self._previous_rsi
        self._previous_rsi = current
        return previous, current

    def _has_inflight_order(self) -> bool:
        """Return whether an entry is still in flight; open exits do not block pyramiding."""
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def _submit_bracket(self, side: OrderSide, reference_price: float) -> None:
        if self.instrument is None or self._has_inflight_order():
            return

        try:
            quantity = self.instrument.make_qty(float(self.config.order_quantity))
        except ValueError:
            return

        take_profit, stop_loss = _bracket_prices(
            side,
            reference_price,
            self.instrument.price_increment.as_double(),
            int(self.config.reward_ticks),
            int(self.config.risk_ticks),
        )
        if take_profit <= 0.0 or stop_loss <= 0.0:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            tp_price=self.instrument.make_price(take_profit),
            tp_post_only=False,
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._previous_rsi = None
