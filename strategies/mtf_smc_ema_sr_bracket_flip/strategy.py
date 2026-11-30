from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-smc-ema-sr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfSmcEmaSrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    m5_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    m15_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    trend_ma_period: PositiveInt = 50
    swing_length: PositiveInt = 100
    ema_fast_period: PositiveInt = 18
    ema_slow_period: PositiveInt = 42
    chart_sma_period: PositiveInt = 100
    tr_avg_period: PositiveInt = 40
    tr_vol_mult: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfSmcEmaSrBracketFlip(Strategy):
    """SMC-style EMA cross with multi-timeframe SMA filter and percent brackets.

    FMZ index 4071 (Multi-Timeframe-Smart-Money-Concept-Support-and-Resistance-Dynamic-Trading-Strategy.md).
    Executable Pine: EMA(9/21) cross with price above/below 50-bar swing low/high, 5m and 15m
    SMA(50) trend filters, SMA(50) breaker block and TR volatility filter; fixed pip TP/SL
    converted to ``1%`` percent brackets (B-class). Source ``period: 2d`` unsupported →
    ``1-DAY-LAST-EXTERNAL``; chart-bar lengths rescaled ×2 (2880m→1440m); 5m/15m SMA(50)
    trends unchanged on native feeds.

    Changelog 2026-08-18: rescale chart EMA/SMA/swing/TR lengths after 2d→1d TF remap.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending; brackets are
    set only for a submitted entry. After a restart without bracket state they are
    rebuilt from the actual average entry; a net position without a strategy position
    record is closed. Bracket exits latch until flat with nothing pending.
    """

    def __init__(self, config: MtfSmcEmaSrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.take_profit_pct >= 100.0:
            raise ValueError("take_profit_pct must be below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.m5_bar_type = BarType.from_str(f"{config.instrument_id}-{config.m5_bar_spec}")
        self.m15_bar_type = BarType.from_str(f"{config.instrument_id}-{config.m15_bar_spec}")
        swing = int(config.swing_length)
        self._highs: deque[float] = deque(maxlen=swing)
        self._lows: deque[float] = deque(maxlen=swing)
        self._m5_trend = SimpleMovingAverage(int(config.trend_ma_period))
        self._m15_trend = SimpleMovingAverage(int(config.trend_ma_period))
        self._m5_trend_value: float | None = None
        self._m15_trend_value: float | None = None
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._chart_sma = SimpleMovingAverage(int(config.chart_sma_period))
        self._tr_values: deque[float] = deque(maxlen=int(config.tr_avg_period))
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._prev_close: float | None = None
        self._prev_sma: float | None = None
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
        self.request_bars(self.m5_bar_type, start=start)
        self.request_bars(self.m15_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.m5_bar_type)
        self.subscribe_bars(self.m15_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.m5_bar_type:
            self._advance_m5(data)
        elif data.bar_type == self.m15_bar_type:
            self._advance_m15(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.m5_bar_type:
            self._advance_m5(bar)
            return
        if bar.bar_type == self.m15_bar_type:
            self._advance_m15(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )

        buy_sig, sell_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if buy_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif sell_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart without bracket state: rebuild the percent brackets from the actual entry.
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._set_brackets(long=is_long, entry=entry)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        if long:
            self._take_profit_price = entry * (1.0 + tp_ratio)
            self._stop_price = entry * (1.0 - sl_ratio)
        else:
            self._take_profit_price = entry * (1.0 - tp_ratio)
            self._stop_price = entry * (1.0 + sl_ratio)

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(long=side == OrderSide.BUY, entry=close)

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
        self._open(side, price)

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

    def _advance_m5(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._m5_trend.update_raw(close)
        if self._m5_trend.initialized:
            self._m5_trend_value = float(self._m5_trend.value)

    def _advance_m15(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._m15_trend.update_raw(close)
        if self._m15_trend.initialized:
            self._m15_trend_value = float(self._m15_trend.value)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
            self._tr_values.append(tr)
        self._highs.append(high)
        self._lows.append(low)
        prev_fast = self._prev_ema_fast
        prev_slow = self._prev_ema_slow
        prev_sma = self._prev_sma
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._chart_sma.update_raw(close)

        buy_sig = sell_sig = False
        if (
            trade
            and prev_fast is not None
            and prev_slow is not None
            and prev_sma is not None
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._chart_sma.initialized
            and self._m5_trend_value is not None
            and self._m15_trend_value is not None
            and len(self._highs) >= int(self.config.swing_length)
            and len(self._tr_values) >= int(self.config.tr_avg_period)
        ):
            swing_low = min(self._lows)
            swing_high = max(self._highs)
            ema_fast = float(self._ema_fast.value)
            ema_slow = float(self._ema_slow.value)
            sma = float(self._chart_sma.value)
            breaker = (
                _crossed_over(prev_close or close, prev_sma, close, sma)
                or _crossed_under(prev_close or close, prev_sma, close, sma)
            )
            tr_avg = sum(self._tr_values) / len(self._tr_values)
            news_vol = (prev_close is not None) and (
                max(high - low, abs(high - prev_close), abs(low - prev_close)) > tr_avg * float(
                    self.config.tr_vol_mult,
                )
            )
            buy_sig = (
                _crossed_over(prev_fast, prev_slow, ema_fast, ema_slow)
                and close > swing_low
                and not breaker
                and close > self._m5_trend_value
                and close > self._m15_trend_value
                and not news_vol
            )
            sell_sig = (
                _crossed_under(prev_fast, prev_slow, ema_fast, ema_slow)
                and close < swing_high
                and not breaker
                and close < self._m5_trend_value
                and close < self._m15_trend_value
                and not news_vol
            )

        self._prev_ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
        self._prev_ema_slow = float(self._ema_slow.value) if self._ema_slow.initialized else None
        self._prev_close = close
        self._prev_sma = float(self._chart_sma.value) if self._chart_sma.initialized else None
        return buy_sig, sell_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if long:
            return (
                self._stop_price > 0.0
                and low <= self._stop_price
                or self._take_profit_price > 0.0
                and high >= self._take_profit_price
            )
        return (
            self._stop_price > 0.0
            and high >= self._stop_price
            or self._take_profit_price > 0.0
            and low <= self._take_profit_price
        )

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self.unsubscribe_bars(self.m5_bar_type)
        self.unsubscribe_bars(self.m15_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._m5_trend.reset()
        self._m15_trend.reset()
        self._m5_trend_value = None
        self._m15_trend_value = None
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._chart_sma.reset()
        self._tr_values.clear()
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_close = None
        self._prev_sma = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
