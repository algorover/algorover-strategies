from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class ChannelMaTrendBounceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 5
    ma_length: PositiveInt = 150
    atr_sma_length: PositiveInt = 10
    atr_stop_multiple: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0



class ChannelMaTrendBounceFlip(Strategy):
    """Channel bounce with SMA trend filter and fixed ATR stop.

    FMZ index 5615 (Long-Term-Trend-Reversal-Strategy.md). Long when close is
    above SMA and below prior channel low; exit long above prior channel high.
    Short when below SMA and above prior channel high; exit short below prior
    channel low. Fixed stop at entry from prior-bar SMA(TR,10) times multiple.
    Source ``period: 45m`` maps to ``1-HOUR-LAST-EXTERNAL`` (Binance has no 45m);
    channel 7 and MA 200 rescaled to 5 and 150 bars.

    Review 2026-08-21: stop uses prior-bar SMA(TR) and entry close anchor.
    """

    def __init__(self, config: ChannelMaTrendBounceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.channel_length))
        self._lows: deque[float] = deque(maxlen=int(config.channel_length))
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._tr_values: deque[float] = deque(maxlen=int(config.atr_sma_length))
        self._prev_close: float | None = None
        self._prev_channel_high: float | None = None
        self._prev_channel_low: float | None = None
        self._prev_tr_sma: float | None = None
        self._stop_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long or is_short:
            if is_long:
                stop_hit = self._stop_price > 0.0 and low <= self._stop_price
                if stop_hit:
                    self.close_all_positions(trade_id, reduce_only=True)
                    is_long = False
                    self._stop_price = 0.0
            elif is_short:
                stop_hit = self._stop_price > 0.0 and high >= self._stop_price
                if stop_hit:
                    self.close_all_positions(trade_id, reduce_only=True)
                    is_short = False
                    self._stop_price = 0.0

        if self._has_pending():
            return

        if is_long and signals["close_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            self._stop_price = 0.0
        elif is_short and signals["close_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            self._stop_price = 0.0

        if self._has_pending():
            return

        if signals["buy"] and not is_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            entry_px = close
            self._enter(OrderSide.BUY, entry_px)
            entry_tr_sma = signals.get("entry_tr_sma")
            if entry_tr_sma is not None:
                self._stop_price = entry_px - float(self.config.atr_stop_multiple) * entry_tr_sma
        elif signals["sell"] and not is_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            entry_px = close
            self._enter(OrderSide.SELL, entry_px)
            entry_tr_sma = signals.get("entry_tr_sma")
            if entry_tr_sma is not None:
                self._stop_price = entry_px + float(self.config.atr_stop_multiple) * entry_tr_sma

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        true_range = high - low
        if prev_close is not None:
            true_range = max(true_range, abs(high - prev_close), abs(low - prev_close))
        self._tr_values.append(true_range)
        tr_sma = (
            sum(self._tr_values) / len(self._tr_values)
            if len(self._tr_values) == int(self.config.atr_sma_length)
            else None
        )
        lagged_tr_sma = self._prev_tr_sma

        self._highs.append(high)
        self._lows.append(low)
        self._ma.update_raw(close)

        channel_high = max(self._highs) if len(self._highs) == int(self.config.channel_length) else None
        channel_low = min(self._lows) if len(self._lows) == int(self.config.channel_length) else None

        buy = sell = close_long = close_short = False
        if (
            trade
            and self._ma.initialized
            and channel_high is not None
            and channel_low is not None
            and self._prev_channel_high is not None
            and self._prev_channel_low is not None
        ):
            ma = float(self._ma.value)
            buy = close > ma and close < self._prev_channel_low
            sell = close < ma and close > self._prev_channel_high
            close_long = close > self._prev_channel_high
            close_short = close < self._prev_channel_low

        self._prev_channel_high = channel_high
        self._prev_channel_low = channel_low
        self._prev_close = close
        if tr_sma is not None:
            self._prev_tr_sma = tr_sma

        if not trade or not self._ma.initialized:
            return None
        return {
            "buy": buy,
            "sell": sell,
            "close_long": close_long,
            "close_short": close_short,
            "entry_tr_sma": lagged_tr_sma,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
                strategy_slug="channel-ma-trend-bounce-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="channel-ma-trend-bounce-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._ma.reset()
        self._tr_values.clear()
        self._prev_close = None
        self._prev_channel_high = None
        self._prev_channel_low = None
        self._prev_tr_sma = None
        self._stop_price = 0.0

        return True
