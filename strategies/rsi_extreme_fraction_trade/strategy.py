from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class RsiExtremeFractionTradeConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    trade_fraction: PositiveFloat = 0.01
    notional_fraction: PositiveFloat = 0.01
    warmup_days: PositiveInt = 30


class RsiExtremeFractionTrade(Strategy):
    """RSI extreme partial buy/sell on 1% slices.

    FMZ index 5161 (练习01RSI.md). Executable Python: ``PERIOD_H1 * 4`` bars,
    sell 1% of holdings when RSI>70, buy 1% of balance when RSI<30. FMZ
    ``TA.RSI`` is 0–100; Nautilus RSI is scaled to 0–100 before compare.
    Source ``PERIOD_H1*4`` → ``4-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: RsiExtremeFractionTradeConfig) -> None:
        super().__init__(config)
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        if config.trade_fraction > 1.0 or config.notional_fraction > 1.0:
            raise ValueError("fractions must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar.close.as_double(), trade=True)
        if signal is None or self._has_pending():
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        if signal == "sell" and self.portfolio.is_net_long(trade_id):
            self._reduce_long(close)
        elif signal == "buy" and not self.portfolio.is_net_long(trade_id):
            self._enter(OrderSide.BUY, close, fraction=float(self.config.trade_fraction))
        elif signal == "buy":
            self._enter(OrderSide.BUY, close, fraction=float(self.config.trade_fraction))

    def _advance(self, close: float, *, trade: bool) -> str | None:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None
        rsi = float(self._rsi.value) * 100.0
        if not trade:
            return None
        if rsi > float(self.config.rsi_overbought):
            return "sell"
        if rsi < float(self.config.rsi_oversold):
            return "buy"
        return None

    def _reduce_long(self, price: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        position = positions[0]
        raw = float(position.quantity) * float(self.config.trade_fraction)
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if quantity <= 0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _enter(self, side: OrderSide, price: float, *, fraction: float) -> None:
        quantity = self._qty(price, fraction=fraction)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, *, fraction: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        raw = balance.as_double() * fraction / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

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
        self._rsi.reset()
