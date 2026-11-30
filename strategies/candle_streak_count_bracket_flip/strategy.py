from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CandleStreakCountBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    bar_counter: PositiveInt = 5
    take_profit_pct: PositiveFloat = 0.06
    stop_loss_pct: PositiveFloat = 0.03
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class CandleStreakCountBracketFlip(Strategy):
    """Consecutive candle streak entries with trend bias brackets.

    FMZ index 5671 (顺势均线K线计数策略Moving-Average-Candle-Count-Trend-Following-Strategy.md).
    Pine: long on ``barsFromUp == bar_counter``, short on ``barsFromDn == bar_counter``;
    close on opposite streak; bracket TP/SL from ``valuewhen`` entry when
    ``sinceNDN > sinceNUP`` (long) or ``sinceNDN < sinceNUP`` (short). Pine used
    absolute 60/30 price points on crypto — converted to 0.06%/0.03% defaults.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``. Review 2026-08-21: ``barssince``
    starts na until first signal; brackets follow ``strategy.exit`` ``when=`` trend gate.
    """

    def __init__(self, config: CandleStreakCountBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars_from_up = 0
        self._bars_from_dn = 0
        self._since_long_signal: int | None = None
        self._since_short_signal: int | None = None
        self._long_entry_price = 0.0
        self._short_entry_price = 0.0
        self._vol_stop = 0.0
        self._take_profit = 0.0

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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long:
            if signals["buy_trend"] and self._long_entry_price > 0.0:
                self._arm_bracket(self._long_entry_price, long=True)
            else:
                self._clear_bracket()
        elif is_short:
            if signals["sell_trend"] and self._short_entry_price > 0.0:
                self._arm_bracket(self._short_entry_price, long=False)
            else:
                self._clear_bracket()
        else:
            self._clear_bracket()
        if (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            is_long = is_short = False
        if self._has_pending():
            return
        if is_long and signals["close_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            is_long = False
        if is_short and signals["close_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_bracket()
            is_short = False
        if signals["long"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
            self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_bracket()
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        green = close > open_
        red = close < open_
        if green:
            self._bars_from_up += 1
            self._bars_from_dn = 0
        elif red:
            self._bars_from_dn += 1
            self._bars_from_up = 0
        else:
            self._bars_from_up = 0
            self._bars_from_dn = 0

        need = int(self.config.bar_counter)
        is_long = self._bars_from_up == need
        is_short = self._bars_from_dn == need
        if is_long:
            self._since_long_signal = 0
            self._long_entry_price = close
        elif self._since_long_signal is not None:
            self._since_long_signal += 1
        if is_short:
            self._since_short_signal = 0
            self._short_entry_price = close
        elif self._since_short_signal is not None:
            self._since_short_signal += 1

        buy_trend = (
            self._since_short_signal is not None
            and self._since_long_signal is not None
            and self._since_short_signal > self._since_long_signal
        )
        sell_trend = (
            self._since_short_signal is not None
            and self._since_long_signal is not None
            and self._since_short_signal < self._since_long_signal
        )
        if not trade:
            return None
        return {
            "long": is_long,
            "short": is_short,
            "close_long": is_short,
            "close_short": is_long,
            "buy_trend": buy_trend,
            "sell_trend": sell_trend,
        }

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        if entry <= 0.0:
            return
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        if long:
            self._vol_stop = entry * (1.0 - stop_pct)
            self._take_profit = entry * (1.0 + tp_pct)
        else:
            self._vol_stop = entry * (1.0 + stop_pct)
            self._take_profit = entry * (1.0 - tp_pct)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._vol_stop <= 0.0:
            return False
        if is_long:
            return low <= self._vol_stop or high >= self._take_profit
        return high >= self._vol_stop or low <= self._take_profit

    def _clear_bracket(self) -> None:
        self._vol_stop = 0.0
        self._take_profit = 0.0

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
                strategy_slug="candle-streak-count-bracket-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candle-streak-count-bracket-flip", instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self._bars_from_up = 0
        self._bars_from_dn = 0
        self._since_long_signal = None
        self._since_short_signal = None
        self._long_entry_price = 0.0
        self._short_entry_price = 0.0
        self._clear_bracket()

        return True
