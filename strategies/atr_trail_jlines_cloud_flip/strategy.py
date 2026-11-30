from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AtrTrailJlinesCloudFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tf2_bar_spec: str = "3-MINUTE-LAST-EXTERNAL"
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    atr_period: PositiveInt = 10
    atr_multiplier: PositiveFloat = 2.0
    jlines_short_length: PositiveInt = 72
    jlines_long_length: PositiveInt = 89
    take_profit_pct: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90


class AtrTrailJlinesCloudFlip(Strategy):
    """ATR trailing-stop flip with dual JLines cloud and daily-open filter.

    FMZ index 3947 (Multi-Indicator-ATR-Trailing-Stop-Smart-Trading-Strategy.md).
    ``pos`` flips on ATR trailing-stop cross vs prior stop; entries require both 1m and 3m JLines
    bullish/bearish alignment and price vs daily open. Pine absolute target/stop 40
    points converted to percent brackets. Source ``period: 1m`` with TF2 ``3`` minutes.
    Review 2026-08-18: pos flip compares close to prior-bar trail stop.
    """

    def __init__(self, config: AtrTrailJlinesCloudFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.jlines_short_length >= config.jlines_long_length:
            raise ValueError("jlines_short_length must be less than jlines_long_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        inst = str(config.instrument_id)
        self.tf2_bar_type = BarType.from_str(f"{inst}-{config.tf2_bar_spec}")
        self.daily_bar_type = BarType.from_str(f"{inst}-{config.daily_bar_spec}")
        self._ema1_short = ExponentialMovingAverage(int(config.jlines_short_length))
        self._ema1_long = ExponentialMovingAverage(int(config.jlines_long_length))
        self._ema2_short = ExponentialMovingAverage(int(config.jlines_short_length))
        self._ema2_long = ExponentialMovingAverage(int(config.jlines_long_length))
        self._trail_stop: float | None = None
        self._pos = 0
        self._prev_close: float | None = None
        self._prev_trail: float | None = None
        self._pending_atr: list[float] = []
        self._atr_val: float | None = None
        self._daily_open = 0.0
        self._is_long_flag = False
        self._is_short_flag = False
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._vol_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.tf2_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.tf2_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._daily_open = data.open.as_double()
        elif data.bar_type == self.tf2_bar_type:
            self._update_tf2(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._daily_open = bar.open.as_double()
            return
        if bar.bar_type == self.tf2_bar_type:
            self._update_tf2(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            tp = float(self.config.take_profit_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            if is_long:
                if high >= self._take_profit or low <= self._vol_stop:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._clear_flags()
                    is_long = False
            elif is_short:
                if low <= self._take_profit or high >= self._vol_stop:
                    self.close_all_positions(trade_id, reduce_only=True)
                    self._clear_flags()
                    is_short = False

        signal = self._advance(bar, trade=True)
        if signal is None or self._has_pending():
            return
        buy_sig, sell_sig = signal
        if buy_sig and not self._is_long_flag and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            self._is_long_flag = True
            self._is_short_flag = False
            self._entry_price = close
            tp = float(self.config.take_profit_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            self._take_profit = close * (1.0 + tp)
            self._vol_stop = close * (1.0 - sl)
            self._enter(OrderSide.BUY, close)
        elif sell_sig and not self._is_short_flag and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            self._is_short_flag = True
            self._is_long_flag = False
            self._entry_price = close
            tp = float(self.config.take_profit_pct) / 100.0
            sl = float(self.config.stop_loss_pct) / 100.0
            self._take_profit = close * (1.0 - tp)
            self._vol_stop = close * (1.0 + sl)
            self._enter(OrderSide.SELL, close)

    def _update_tf2(self, close: float) -> None:
        self._ema2_short.update_raw(close)
        self._ema2_long.update_raw(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_trail = self._prev_trail

        self._ema1_short.update_raw(close)
        self._ema1_long.update_raw(close)
        atr = self._update_atr(high, low, close)
        if atr is None:
            self._prev_close = close
            return None
        n_loss = float(self.config.atr_multiplier) * atr
        if self._trail_stop is None:
            self._trail_stop = close - n_loss
        else:
            prev_stop = self._trail_stop
            if prev_close is not None and prev_close > prev_stop and close > prev_stop:
                self._trail_stop = max(prev_stop, close - n_loss)
            elif prev_close is not None and prev_close < prev_stop and close < prev_stop:
                self._trail_stop = min(prev_stop, close + n_loss)
            else:
                self._trail_stop = close - n_loss if close > prev_stop else close + n_loss

        prev_pos = self._pos
        if prev_close is not None and prev_trail is not None:
            if prev_close < prev_trail and close > prev_trail:
                self._pos = 1
            elif prev_close > prev_trail and close < prev_trail:
                self._pos = -1
        self._prev_trail = self._trail_stop
        self._prev_close = close

        if not (
            self._ema1_short.initialized
            and self._ema1_long.initialized
            and self._ema2_short.initialized
            and self._ema2_long.initialized
        ):
            return None

        ema1_s = float(self._ema1_short.value)
        ema1_l = float(self._ema1_long.value)
        ema2_s = float(self._ema2_short.value)
        ema2_l = float(self._ema2_long.value)
        dopen = self._daily_open
        buy_sig = (
            trade
            and self._pos == 1
            and prev_pos != 1
            and ema1_s > ema1_l
            and ema2_s > ema2_l
            and ema1_s > ema2_s
            and (dopen <= 0.0 or close > dopen)
        )
        sell_sig = (
            trade
            and self._pos == -1
            and prev_pos != -1
            and ema1_s < ema1_l
            and ema2_s < ema2_l
            and ema1_s < ema2_s
            and (dopen <= 0.0 or close < dopen)
        )
        if not trade:
            return False, False
        return buy_sig, sell_sig

    def _update_atr(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        length = int(self.config.atr_period)
        if self._atr_val is None:
            self._pending_atr.append(tr)
            if len(self._pending_atr) < length:
                return None
            self._atr_val = sum(self._pending_atr) / length
        else:
            self._atr_val = ((length - 1) * self._atr_val + tr) / length
        return self._atr_val

    def _clear_flags(self) -> None:
        self._is_long_flag = False
        self._is_short_flag = False
        self._entry_price = 0.0
        self._take_profit = 0.0
        self._vol_stop = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=self.config.max_equivalent_leverage, price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            validate_order_minimums(quantity=float(quantity), price=price, contract_multiplier=float(self.instrument.multiplier))
            emit_order_sizing_approved(strategy_slug=self.__class__.__name__, context={"price": price, "quantity": float(quantity), "current_equity": equity, "current_gross_exposure": gross, "reserved_open_order_exposure": reserved})
            return quantity
        except (OrderSizingError, ValueError) as error:
            if isinstance(error, OrderSizingError):
                emit_order_sizing_rejection(strategy_slug=self.__class__.__name__, error=error, context={"price": price})
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.tf2_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._ema1_short.reset()
        self._ema1_long.reset()
        self._ema2_short.reset()
        self._ema2_long.reset()
        self._trail_stop = None
        self._pos = 0
        self._prev_close = None
        self._prev_trail = None
        self._pending_atr.clear()
        self._atr_val = None
        self._daily_open = 0.0
        self._clear_flags()
