from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "negroni-ma-rsi-retest-atr-bracket"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self._gain_sum = 0.0
        self._loss_sum = 0.0
        self._prev_close: float | None = None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        change = close - self._prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._prev_close = close
        if not self.initialized:
            self._gain_sum += gain
            self._loss_sum += loss
            self._count += 1
            if self._count == self.period:
                self._avg_gain = self._gain_sum / self.period
                self._avg_loss = self._loss_sum / self.period
                self._set_value()
                self.initialized = True
            return
        self._avg_gain = ((self._avg_gain * (self.period - 1)) + gain) / self.period
        self._avg_loss = ((self._avg_loss * (self.period - 1)) + loss) / self.period
        self._set_value()

    def _set_value(self) -> None:
        if self._avg_loss == 0.0:
            self.value = 100.0 if self._avg_gain > 0.0 else 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._count = 0
        self._gain_sum = 0.0
        self._loss_sum = 0.0
        self._prev_close = None


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._count = 0
        self._seed_sum = 0.0
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._prev_close is not None:
            true_range = max(
                true_range,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        self._prev_close = close
        if not self.initialized:
            self._seed_sum += true_range
            self._count += 1
            if self._count == self.period:
                self.value = self._seed_sum / self.period
                self.initialized = True
            return
        self.value = ((self.value * (self.period - 1)) + true_range) / self.period

    def reset(self) -> None:
        self.value = 0.0
        self.initialized = False
        self._count = 0
        self._seed_sum = 0.0
        self._prev_close = None


class NegroniMaRsiRetestAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    fast_ma_length: PositiveInt = 13
    trend_ma_length: PositiveInt = 32
    slow_ma_length: PositiveInt = 64
    htf_ma_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    rsi_buy_level: PositiveFloat = 55.0
    rsi_sell_level: PositiveFloat = 45.0
    atr_length: PositiveInt = 50
    atr_sl_multiplier: PositiveFloat = 2.0
    atr_tp_multiplier: PositiveFloat = 2.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class NegroniMaRsiRetestAtrBracket(Strategy):
    """Retest fast-EMA entries with RSI and daily EMA filter plus ATR brackets.

    FMZ index 4989 (Moving-Average-Trading-Strategy.md / Negroni MA & RSI). Default
    path: retest entry (``crossunder(close, fast)`` long / ``crossover`` short) with
    ``trend > slow``, RSI(14) above 55 / below 45, and price above/below daily
    EMA(100). ATR(50) brackets at ``2.0×`` / ``2.5×``. Breakout mode, static
    percent SL/TP, and cosmetic HTF plots are omitted. Source ``period: 12h`` →
    ``12-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The market entry of each bracket is sized by that decision; the
    venue stop and target children are reduce-only. An opposite signal closes reduce-only
    first and opens only in ``on_position_closed`` once flat with nothing pending. A
    completed bar through the entry-fixed ATR stop/target cancels the working brackets and
    latches reduce-only closes until flat with nothing pending. After a restart the entry
    ATR is unknown, so an open position without bracket state (or without a strategy
    position record) is closed through the same latch.
    """

    def __init__(self, config: NegroniMaRsiRetestAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.fast_ma_length >= config.trend_ma_length:
            raise ValueError("fast_ma_length must be less than trend_ma_length")
        if config.trend_ma_length >= config.slow_ma_length:
            raise ValueError("trend_ma_length must be less than slow_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._fast = ExponentialMovingAverage(int(config.fast_ma_length))
        self._trend = ExponentialMovingAverage(int(config.trend_ma_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ma_length))
        self._htf_ema = ExponentialMovingAverage(int(config.htf_ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._htf_ema_value: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        trade_id = self.config.instrument_id
        long_sig, short_sig = self._advance_signal(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._submit_bracket(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._submit_bracket(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        self._htf_ema.update_raw(bar.close.as_double())
        if self._htf_ema.initialized:
            self._htf_ema_value = float(self._htf_ema.value)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._fast.update_raw(close)
        self._trend.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)

        long_sig = short_sig = False
        ready = (
            self._fast.initialized
            and self._trend.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and self._htf_ema_value is not None
            and prev_close is not None
            and trade
        )
        if ready:
            fast_val = float(self._fast.value)
            trend_val = float(self._trend.value)
            slow_val = float(self._slow.value)
            htf_val = float(self._htf_ema_value)
            rsi_val = float(self._rsi.value)
            retest_long = prev_close >= fast_val and close < fast_val
            retest_short = prev_close <= fast_val and close > fast_val
            trend_long = trend_val > slow_val
            trend_short = trend_val < slow_val
            long_sig = (
                retest_long
                and trend_long
                and rsi_val > float(self.config.rsi_buy_level)
                and close > htf_val
            )
            short_sig = (
                retest_short
                and trend_short
                and rsi_val < float(self.config.rsi_sell_level)
                and close < htf_val
            )

        self._prev_close = close
        return long_sig, short_sig

    def _submit_bracket(self, side: OrderSide, close: float) -> None:
        assert self.instrument is not None
        atr_distance = float(self._atr.value) * float(self.config.atr_sl_multiplier)
        tp_distance = float(self._atr.value) * float(self.config.atr_tp_multiplier)
        if atr_distance <= 0.0 or tp_distance <= 0.0:
            return
        if side is OrderSide.BUY:
            stop_loss = close - atr_distance
            take_profit = close + tp_distance
        else:
            stop_loss = close + atr_distance
            take_profit = close - tp_distance

        quantity = self._qty(close)
        if quantity is None:
            return

        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            entry_order_type=OrderType.MARKET,
            tp_price=self.instrument.make_price(take_profit),
            sl_trigger_price=self.instrument.make_price(stop_loss),
        )
        self._stop_price = stop_loss
        self._take_profit_price = take_profit

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Entry-fixed ATR stop/target; missing bracket or position state means exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart or foreign net position: the entry ATR is unknown, so do not hold it.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._submit_bracket(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._trend.reset()
        self._slow.reset()
        self._htf_ema.reset()
        self._rsi.reset()
        self._atr.reset()
        self._htf_ema_value = None
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
