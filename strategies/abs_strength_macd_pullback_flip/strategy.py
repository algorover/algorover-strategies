from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class AbsStrengthMacdPullbackFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 9
    ema_mid: PositiveInt = 21
    ema_slow: PositiveInt = 50
    abs_sma_length: PositiveInt = 50
    macd_fast: PositiveInt = 23
    macd_slow: PositiveInt = 11
    macd_signal: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 90


class AbsStrengthMacdPullbackFlip(Strategy):
    """Trend-stack pullback via absolute strength and MACD histogram.

    FMZ index 3571 (The-Breakthrough-Callback-Trading-Strategy.md). Pine long when
    ``abs_final > 0``, ``hist < 0``, and EMA(9/21/50) bear stack; short on the
    mirrored bull stack; ``strategy.close`` on the opposite composite signal.
    MACD uses open source, EMA fast/slow, SMA signal. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-17: EMA/MACD still advance when the
    absolute-strength window is not ready; sticky long/short flip on the same bar
    (Pine ``strategy.entry`` then ``strategy.close``), with pending only gating new
    submits.
    """

    def __init__(self, config: AbsStrengthMacdPullbackFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema9 = ExponentialMovingAverage(int(config.ema_fast))
        self._ema21 = ExponentialMovingAverage(int(config.ema_mid))
        self._ema50 = ExponentialMovingAverage(int(config.ema_slow))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = SimpleMovingAverage(int(config.macd_signal))
        self._abs_partial_hist: deque[float] = deque(maxlen=int(config.abs_sma_length))
        self._abs_top = 0.0
        self._abs_bottom = 0.0
        self._prev_close: float | None = None
        self._entry_price = 0.0
        self._hold_bars = 0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        long_sig, short_sig = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return

        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _absolute_strength_partial(self, close: float) -> float | None:
        if self._prev_close is None or self._prev_close == 0.0 or close == 0.0:
            return None
        if close > self._prev_close:
            self._abs_top += close / self._prev_close
        if close <= self._prev_close:
            self._abs_bottom += self._prev_close / close
        top = self._abs_top
        bottom = self._abs_bottom
        if top + bottom / 2.0 < 0.0:
            return None
        half_bottom = bottom / 2.0
        if half_bottom == 0.0:
            return None
        return 1.0 - 1.0 / (1.0 + (top / 2.0) / half_bottom)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        abs_partial = self._absolute_strength_partial(close)
        self._prev_close = close
        if abs_partial is not None:
            self._abs_partial_hist.append(abs_partial)

        self._ema9.update_raw(close)
        self._ema21.update_raw(close)
        self._ema50.update_raw(close)
        self._macd_fast.update_raw(open_)
        self._macd_slow.update_raw(open_)
        if not (
            self._ema9.initialized
            and self._ema21.initialized
            and self._ema50.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None

        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None

        abs_len = int(self.config.abs_sma_length)
        if abs_partial is None or len(self._abs_partial_hist) < abs_len:
            return None
        abs_sma = sum(self._abs_partial_hist) / len(self._abs_partial_hist)
        abs_final = abs_partial - abs_sma
        hist = macd - float(self._macd_signal.value)

        out9 = float(self._ema9.value)
        out21 = float(self._ema21.value)
        out50 = float(self._ema50.value)
        long_sig = abs_final > 0.0 and hist < 0.0 and out9 < out21 < out50
        short_sig = abs_final < 0.0 and hist > 0.0 and out9 > out21 > out50

        if not trade:
            return None
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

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
            self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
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
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="abs-strength-macd-pullback-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="abs-strength-macd-pullback-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema9.reset()
        self._ema21.reset()
        self._ema50.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._abs_partial_hist.clear()
        self._abs_top = 0.0
        self._abs_bottom = 0.0
        self._prev_close = None
        self._clear_risk_state()
