from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None:
            self._avg_gain = gain
            self._avg_loss = loss
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0:
            self.value = 100.0 if self._avg_gain > 0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self._avg_gain = None
        self._avg_loss = None
        self._previous_close = None
        self.value = None


class RsiOversoldPyramidLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 11
    rsi_entry: PositiveFloat = 20.0
    rsi_exit: PositiveFloat = 79.0
    stop_loss_pct: PositiveFloat = 0.014
    take_profit_pct: PositiveFloat = 0.035
    add_more_pct: PositiveFloat = 0.02
    add_more_qty: PositiveFloat = 3.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class RsiOversoldPyramidLong(Strategy):
    """RSI oversold long with take-profit exit and fixed-qty dip adds.

    FMZ index 3762 (多周期RSI超卖反转策略-Multi-Timeframe-RSI-Oversold-Reversal-Strategy.md).
    Executable Pine: open long on RSI < 20 when flat; exit on RSI > 79 or take-profit;
    add fixed ``qty=3`` when close drops 2% below the frozen entry anchor (Pine
    ``entryPrice`` only updates on oversold bars, so the dip threshold stays stable once
    RSI leaves oversold). Stop-loss is computed in Pine but never closes. EMA(290) omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-17: fix entry only when flat; ``add_more_qty`` fixed units (not
    balance fraction × mult); anchor entry price for dip adds / TP.
    """

    def __init__(self, config: RsiOversoldPyramidLongConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_period))
        self._entry_price = 0.0
        self._take_profit_price = 0.0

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._entry_price <= 0.0:
            self._sync_entry_anchor()

        if is_long and self._entry_price > 0.0:
            dip_level = self._entry_price * (1.0 - float(self.config.add_more_pct))
            if close < dip_level:
                self._enter_fixed(float(self.config.add_more_qty))

        if state["exit"]:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
            return

        if state["entry"] and not is_long:
            self._entry_price = close
            self._take_profit_price = close * (1.0 + float(self.config.take_profit_pct))
            self._enter_fraction(close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        rsi = self._rsi.update(close)
        if rsi is None:
            return None
        if not trade:
            return {"entry": False, "exit": False}

        entry = rsi < float(self.config.rsi_entry)
        exit_signal = rsi > float(self.config.rsi_exit)
        if self._entry_price > 0.0 and close > self._take_profit_price:
            exit_signal = True
        return {"entry": entry, "exit": exit_signal}

    def _sync_entry_anchor(self) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        avg = float(positions[0].avg_px_open)
        self._entry_price = avg
        self._take_profit_price = avg * (1.0 + float(self.config.take_profit_pct))

    def _reset_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_fraction(self, price: float) -> None:
        quantity = self._qty_fraction(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _enter_fixed(self, qty: float) -> None:
        assert self.instrument is not None
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty_fraction(self, price: float):
        assert self.instrument is not None
        account = self.cache.account_for_venue(self.config.instrument_id.venue)
        balance = account.balance_total(self.instrument.settlement_currency) if account else None
        if balance is None:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.instrument.multiplier)
        )
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._reset_bracket()
