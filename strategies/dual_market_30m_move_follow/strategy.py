from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class DualMarket30mMoveFollowConfig(StrategyConfig, frozen=True):
    signal_instrument_id: InstrumentId
    signal_bar_type: BarType
    trade_instrument_id: InstrumentId
    trade_bar_type: BarType
    move_threshold_pct: PositiveFloat = 0.1
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    notional_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 10


class DualMarket30mMoveFollow(Strategy):
    """Trade leg follows a 30-minute signal-market candle move (same direction).

    FMZ index 2988 (基于两个市场价格关系的套利交易策略-Price-Relationship-based-Arbitrage-Trading-Strategy-Between-Two-Markets.md).
    Executable Pine: when signal bar moves ≤ -0.1% open short; when ≥ +0.1% open
    long; exits use percent TP/SL. Pine fetches BTC for the signal and trades the
    chart symbol in the **same** direction (overview entry rules match). Narrative
    ``负相关`` wording contradicts both the Pine entries and the overview trade
    rules — do **not** invert. Dual-instrument approximation: BTC 30m signal leg,
    ETH 30m trade leg, same-direction mapping. Bar-only.

    Changelog:
    - 2026-08-13: While the entry signal still holds, refresh TP/SL from the trade
      leg close to match Pine re-issuing ``strategy.exit`` each bar.
    - 2026-08-13: Fix REAL_BUG — first port inverted entries vs Pine (A down→long /
      A up→short). Restored same-direction; renamed package from
      ``dual_market_30m_inverse_move`` to ``dual_market_30m_move_follow``.
    """

    def __init__(self, config: DualMarket30mMoveFollowConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.signal_instrument: Instrument | None = None
        self.trade_instrument: Instrument | None = None
        self._last_trade_close = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.signal_instrument = self.cache.instrument(self.config.signal_instrument_id)
        self.trade_instrument = self.cache.instrument(self.config.trade_instrument_id)
        if self.signal_instrument is None or self.trade_instrument is None:
            self.log.error("Signal or trade instrument unavailable")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.signal_bar_type, start=start)
        self.request_bars(self.config.trade_bar_type, start=start)
        self.subscribe_bars(self.config.signal_bar_type)
        self.subscribe_bars(self.config.trade_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            return

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.trade_bar_type:
            self._manage_trade_leg(bar)
        elif bar.bar_type == self.config.signal_bar_type:
            self._evaluate_signal(bar)

    def _evaluate_signal(self, bar: Bar) -> None:
        if self.trade_instrument is None or self._has_pending():
            return
        open_px = bar.open.as_double()
        if open_px <= 0.0:
            return
        change_pct = (bar.close.as_double() - open_px) / open_px * 100.0
        threshold = float(self.config.move_threshold_pct)
        # Pine: long_condition = change >= +threshold; short_condition = change <= -threshold
        long_sig = change_pct >= threshold
        short_sig = change_pct <= -threshold
        if not long_sig and not short_sig:
            return

        trade_id = self.config.trade_instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if self._last_trade_close <= 0.0:
            return
        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            self._enter(OrderSide.BUY, self._last_trade_close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            self._enter(OrderSide.SELL, self._last_trade_close)
        elif long_sig and is_long:
            self._set_brackets(OrderSide.BUY, self._last_trade_close)
        elif short_sig and is_short:
            self._set_brackets(OrderSide.SELL, self._last_trade_close)

    def _manage_trade_leg(self, bar: Bar) -> None:
        trade_id = self.config.trade_instrument_id
        if self.trade_instrument is None or self._has_pending():
            return
        close = bar.close.as_double()
        self._last_trade_close = close
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not is_long and not is_short:
            return

        if is_long:
            if self._take_profit_price > 0.0 and high >= self._take_profit_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            elif self._stop_price > 0.0 and low <= self._stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
        elif is_short:
            if self._take_profit_price > 0.0 and low <= self._take_profit_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
            elif self._stop_price > 0.0 and high >= self._stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()

    def _set_brackets(self, side: OrderSide, reference_price: float) -> None:
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit_price = reference_price * (1.0 + tp_ratio)
            self._stop_price = reference_price * (1.0 - sl_ratio)
        else:
            self._take_profit_price = reference_price * (1.0 - tp_ratio)
            self._stop_price = reference_price * (1.0 + sl_ratio)

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None or self.trade_instrument is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.trade_instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._set_brackets(side, reference_price)

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.trade_instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.trade_instrument is not None
        account = self.cache.account_for_venue(self.config.trade_instrument_id.venue)
        balance = account.balance_total(self.trade_instrument.settlement_currency) if account else None
        if balance is None or price <= 0.0:
            return None
        raw = balance.as_double() * self.config.notional_fraction / (
            price * float(self.trade_instrument.multiplier)
        )
        try:
            return self.trade_instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        for instrument_id in (self.config.signal_instrument_id, self.config.trade_instrument_id):
            self.cancel_all_orders(instrument_id)
            self.close_all_positions(instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.signal_bar_type)
        self.unsubscribe_bars(self.config.trade_bar_type)

    def on_reset(self) -> None:
        self._last_trade_close = 0.0
        self._clear_brackets()
