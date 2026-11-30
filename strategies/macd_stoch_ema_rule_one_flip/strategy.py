from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-stoch-ema-rule-one-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _sma_window(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    return sum(window) / period


class MacdStochEmaRuleOneFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast_length: PositiveInt = 8
    macd_slow_length: PositiveInt = 17
    macd_signal_length: PositiveInt = 9
    stochastic_length: PositiveInt = 14
    stochastic_overbought: PositiveFloat = 80.0
    stochastic_oversold: PositiveFloat = 20.0
    ema_signal_length: PositiveInt = 10
    stoch_smooth_k: PositiveInt = 5
    stoch_smooth_d: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class MacdStochEmaRuleOneFlip(Strategy):
    """MACD delta, stochastic and EMA triple-confirmation flip.

    FMZ index 4005 (多指标趋势追踪交易策略Trend-Following-Trading-Strategy-Based-on-Multiple-Indicators.md).
    Long when any of three AND-groups fire: MACD delta cross up with K>D and close>EMA,
    MACD delta>0 with K cross above D and close>EMA, or MACD delta>0 with K>D and close
    cross above EMA; short mirrors. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending; no entry
    on that path.
    """

    def __init__(self, config: MacdStochEmaRuleOneFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cap = max(int(config.macd_slow_length), int(config.stochastic_length)) + 10
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=int(config.stochastic_length))
        self._lows: deque[float] = deque(maxlen=int(config.stochastic_length))
        self._macd_fast_ema: float | None = None
        self._macd_slow_ema: float | None = None
        self._macd_signal_ema: float | None = None
        self._prev_macd_delta = 0.0
        self._stoch_raw: deque[float] = deque(maxlen=int(config.stoch_smooth_k))
        self._stoch_k_hist: deque[float] = deque(maxlen=int(config.stoch_smooth_d))
        self._prev_k = 0.0
        self._prev_d = 0.0
        self._ema_signal: float | None = None
        self._prev_close = 0.0
        self._prev_ema = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _stoch_k(self, close: float, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._highs.maxlen:
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        raw = 50.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._stoch_raw.append(raw)
        return _sma_window(self._stoch_raw, int(self.config.stoch_smooth_k))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)

        self._macd_fast_ema = _ema_next(self._macd_fast_ema, close, int(self.config.macd_fast_length))
        self._macd_slow_ema = _ema_next(self._macd_slow_ema, close, int(self.config.macd_slow_length))
        if self._macd_fast_ema is None or self._macd_slow_ema is None:
            return None
        macd_line = self._macd_fast_ema - self._macd_slow_ema
        self._macd_signal_ema = _ema_next(
            self._macd_signal_ema,
            macd_line,
            int(self.config.macd_signal_length),
        )
        if self._macd_signal_ema is None:
            return None
        macd_delta = macd_line - self._macd_signal_ema
        prev_delta = self._prev_macd_delta

        k = self._stoch_k(close, high, low)
        if k is None:
            return None
        self._stoch_k_hist.append(k)
        d = _sma_window(self._stoch_k_hist, int(self.config.stoch_smooth_d))
        if d is None:
            return None

        self._ema_signal = _ema_next(self._ema_signal, close, int(self.config.ema_signal_length))
        if self._ema_signal is None:
            return None

        macd_cross_over = _crossed_over(prev_delta, 0.0, macd_delta, 0.0)
        macd_cross_under = _crossed_under(prev_delta, 0.0, macd_delta, 0.0)
        macd_over = macd_delta > 0.0
        macd_under = macd_delta < 0.0
        prev_k, prev_d = self._prev_k, self._prev_d
        stoch_cross_over = _crossed_over(prev_k, prev_d, k, d)
        stoch_cross_under = _crossed_under(prev_k, prev_d, k, d)
        stoch_over = k > d
        stoch_under = k < d
        ema_val = self._ema_signal
        sma_cross_over = _crossed_over(self._prev_close, self._prev_ema, close, ema_val)
        sma_cross_under = _crossed_under(self._prev_close, self._prev_ema, close, ema_val)
        sma_over = close > ema_val
        sma_under = close < ema_val

        long_sig = (
            (macd_cross_over and stoch_over and sma_over)
            or (macd_over and stoch_cross_over and sma_over)
            or (macd_over and stoch_over and sma_cross_over)
        )
        short_sig = (
            (macd_cross_under and stoch_under and sma_under)
            or (macd_under and stoch_cross_under and sma_under)
            or (macd_under and stoch_under and sma_cross_under)
        )

        self._prev_macd_delta = macd_delta
        self._prev_k, self._prev_d = k, d
        self._prev_close, self._prev_ema = close, ema_val
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
