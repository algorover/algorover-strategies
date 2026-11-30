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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-indicator-ichimoku-confluence-flip"


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return None
        return (max(self._highs) + min(self._lows)) / 2.0


def _stoch_k(highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    window_high = max(list(highs)[-length:])
    window_low = min(list(lows)[-length:])
    close = closes[-1]
    if window_high == window_low:
        return 50.0
    return 100.0 * (close - window_low) / (window_high - window_low)


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    seq = list(values)[-length:]
    return sum(seq) / length


class MultiIndicatorIchimokuConfluenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    stoch_k_smooth: PositiveInt = 3
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_span_b_period: PositiveInt = 52
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiIndicatorIchimokuConfluenceFlip(Strategy):
    """EMA trend, RSI, MACD, stochastic and Ichimoku cloud confluence flip.

    FMZ index 4261 (Multi-Indicator-Dynamic-Position-Size-Volatility-Adaptive-Quantitative-Trading-Strategy.md).
    Long when daily EMA9>EMA21, RSI<50, MACD histogram>0, stochastic %K<80 and
    Senkou Span A>B; short on mirrored conditions. Opposite signal closes and
    flips. Pivot, volume and sentiment plots are omitted. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ATR position-size plot is omitted; managed capital-fraction
    sizing replaces Pine default sizing.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MultiIndicatorIchimokuConfluenceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(12)
        self._macd_slow = ExponentialMovingAverage(26)
        self._macd_signal = ExponentialMovingAverage(9)
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_span_b_period))
        cap = max(int(config.stoch_length), int(config.senkou_span_b_period)) + 5
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_k_smooth) + 2)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _advance(self, *, bar: Bar, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        if not self._macd_fast.initialized:
            return (False, False) if trade else None
        self._macd_slow.update_raw(close)
        if not self._macd_slow.initialized:
            return (False, False) if trade else None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        macd_hist = macd_line
        if self._macd_signal.initialized:
            macd_hist = macd_line - float(self._macd_signal.value)

        tenkan = self._tenkan.update(high, low)
        kijun = self._kijun.update(high, low)
        senkou_b = self._senkou_b.update(high, low)
        raw_k = _stoch_k(self._highs, self._lows, self._closes, int(self.config.stoch_length))
        if raw_k is not None:
            self._raw_stoch.append(raw_k)
        stoch_k = _sma(self._raw_stoch, int(self.config.stoch_k_smooth))

        if not all(
            (
                self._ema_fast.initialized,
                self._ema_slow.initialized,
                self._rsi.initialized,
                self._macd_signal.initialized,
                tenkan is not None,
                kijun is not None,
                senkou_b is not None,
                stoch_k is not None,
            )
        ):
            return (False, False) if trade else None

        senkou_a = (tenkan + kijun) / 2.0
        trend_up = float(self._ema_fast.value) > float(self._ema_slow.value)
        trend_down = float(self._ema_fast.value) < float(self._ema_slow.value)
        cloud_up = senkou_a > senkou_b
        cloud_down = senkou_a < senkou_b
        rsi_val = self._rsi.value * 100.0
        long_sig = trend_up and rsi_val < 50.0 and macd_hist > 0.0 and stoch_k < 80.0 and cloud_up
        short_sig = trend_down and rsi_val > 50.0 and macd_hist < 0.0 and stoch_k > 20.0 and cloud_down
        return long_sig, short_sig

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

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._exit_pending = False
        self._deferred_entry = None
