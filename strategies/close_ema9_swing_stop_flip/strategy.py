from __future__ import annotations

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class CloseEma9SwingStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 7
    swing_lookback: PositiveInt = 8
    atr_length: PositiveInt = 11
    stop_atr_divisor: PositiveFloat = 5.0
    stop_expander: float = 0.0
    warmup_days: PositiveInt = 90


class CloseEma9SwingStopFlip(Strategy):
    """Close vs EMA cross flip with swing ATR stop.

    FMZ index 5050 (Moving-Average-Range-Swallowing-Strategy.md). Default Pine
    ``crossover(close, ema(9))`` / ``crossunder`` entries; ``i_SL=true`` stop at
    entry swing low/high minus ``atr(14)/5`` (long) or plus for short. Defaults
    ``PSMGMT=false``, ``i_MAFilter=false``. Source ``period: 45m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 45m); lengths rescaled 45/60
    (9→7, 10→8, 14→11).
    """

    def __init__(self, config: CloseEma9SwingStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._stop_price = 0.0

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
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long and self._stop_price > 0.0 and low <= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = 0.0
            is_long = False
        elif is_short and self._stop_price > 0.0 and high >= self._stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = 0.0
            is_short = False

        long_sig, short_sig, swing_low, swing_high = self._advance(bar, trade=True)
        if not long_sig and not short_sig:
            return

        if long_sig and swing_low is not None and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            atr_val = float(self._atr.value) if self._atr.initialized else 0.0
            expand = (atr_val / float(self.config.stop_atr_divisor)) * float(self.config.stop_expander)
            self._stop_price = swing_low - expand
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif short_sig and swing_high is not None and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            atr_val = float(self._atr.value) if self._atr.initialized else 0.0
            expand = (atr_val / float(self.config.stop_atr_divisor)) * float(self.config.stop_expander)
            self._stop_price = swing_high + expand
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float | None, float | None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema

        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)
        self._atr.handle_bar(bar)

        swing_low = min(self._lows) if len(self._lows) == self._lows.maxlen else None
        swing_high = max(self._highs) if len(self._highs) == self._highs.maxlen else None

        long_sig = short_sig = False
        if self._ema.initialized and prev_close is not None and prev_ema is not None and trade:
            ema_val = float(self._ema.value)
            long_sig = _crossed_over(prev_close, prev_ema, close, ema_val)
            short_sig = _crossed_under(prev_close, prev_ema, close, ema_val)

        if self._ema.initialized:
            self._prev_ema = float(self._ema.value)
        self._prev_close = close
        return long_sig, short_sig, swing_low, swing_high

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
        assert self.instrument is not None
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
                strategy_slug="close-ema9-swing-stop-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="close-ema9-swing-stop-flip", instrument_id=str(self.config.instrument_id),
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
        self._ema.reset()
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_ema = None
        self._stop_price = 0.0
