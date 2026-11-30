from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AsymmetricChannelMiddleExitBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    buy_channel_period: PositiveInt = 13
    sell_channel_period: PositiveInt = 18
    exit_on_midline: bool = True
    take_profit_pct: PositiveFloat = 46.0
    stop_loss_pct: PositiveFloat = 9.0
    warmup_days: PositiveInt = 30


class AsymmetricChannelMiddleExitBracket(Strategy):
    """Asymmetric Donchian channel breakout with midline exit and percent brackets.

    FMZ index 4971 (短期通道突破策略short-term-trading-strategy.md).
    Long stop breakout at ``highest(buyPeriod)``; short at ``lowest(sellPeriod)``;
    exit stop at channel midline (or opposite rail) plus percent TP/SL that can
    tighten the midline stop. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Stop entries approximated as market when bar high/low breaches channel.
    Review 2026-08-20: refresh channel/pct stop each bar and flip on opposite
    breakout (Pine ``position_size <= 0`` / ``>= 0`` entry guards).
    """

    def __init__(self, config: AsymmetricChannelMiddleExitBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        buy_len = int(config.buy_channel_period)
        sell_len = int(config.sell_channel_period)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._buy_highs: deque[float] = deque(maxlen=buy_len)
        self._buy_lows: deque[float] = deque(maxlen=buy_len)
        self._sell_highs: deque[float] = deque(maxlen=sell_len)
        self._sell_lows: deque[float] = deque(maxlen=sell_len)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._bracket_hit(high=high, low=low, is_long=is_long):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False
            is_short = False
        long_sig, short_sig, long_exit_stop, short_exit_stop = self._advance(bar, trade=True)
        if is_long and long_exit_stop is not None:
            self._refresh_long_stop(long_exit_stop)
        elif is_short and short_exit_stop is not None:
            self._refresh_short_stop(short_exit_stop)
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
                self._arm_brackets(OrderSide.BUY, close, long_exit_stop)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
            if not is_short:
                self._enter(OrderSide.SELL, close)
                self._arm_brackets(OrderSide.SELL, close, short_exit_stop)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._buy_highs.append(high)
        self._buy_lows.append(low)
        self._sell_highs.append(high)
        self._sell_lows.append(low)
        buy_len = int(self.config.buy_channel_period)
        sell_len = int(self.config.sell_channel_period)
        long_sig = short_sig = False
        long_exit_stop: float | None = None
        short_exit_stop: float | None = None
        if len(self._buy_highs) >= buy_len and len(self._sell_lows) >= sell_len:
            buy_enter = max(self._buy_highs)
            buy_low = min(self._buy_lows)
            sell_enter = min(self._sell_lows)
            sell_high = max(self._sell_highs)
            if self.config.exit_on_midline:
                long_exit_stop = (buy_enter + buy_low) / 2.0
                short_exit_stop = (sell_high + sell_enter) / 2.0
            else:
                long_exit_stop = buy_low
                short_exit_stop = sell_high
            if trade:
                long_sig = high >= buy_enter
                short_sig = low <= sell_enter
        if not trade:
            return False, False, None, None
        return long_sig, short_sig, long_exit_stop, short_exit_stop

    def _arm_brackets(
        self,
        side: OrderSide,
        entry: float,
        channel_stop: float | None,
    ) -> None:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        self._entry_price = entry
        if side == OrderSide.BUY:
            self._take_profit_price = entry * (1.0 + tp_pct)
            self._stop_price = self._long_stop_price(channel_stop)
        else:
            self._take_profit_price = entry * (1.0 - tp_pct)
            self._stop_price = self._short_stop_price(channel_stop)

    def _long_stop_price(self, channel_stop: float | None) -> float:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        pct_sl = self._entry_price * (1.0 - sl_pct)
        stop = channel_stop if channel_stop is not None else pct_sl
        return max(stop, pct_sl)

    def _short_stop_price(self, channel_stop: float | None) -> float:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        pct_sl = self._entry_price * (1.0 + sl_pct)
        stop = channel_stop if channel_stop is not None else pct_sl
        return min(stop, pct_sl)

    def _refresh_long_stop(self, channel_stop: float) -> None:
        self._stop_price = self._long_stop_price(channel_stop)

    def _refresh_short_stop(self, channel_stop: float) -> None:
        self._stop_price = self._short_stop_price(channel_stop)

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
            self,
            price,
        )
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="asymmetric-channel-middle-exit-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="asymmetric-channel-middle-exit-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._buy_highs.clear()
        self._buy_lows.clear()
        self._sell_highs.clear()
        self._sell_lows.clear()
        self._clear_brackets()
