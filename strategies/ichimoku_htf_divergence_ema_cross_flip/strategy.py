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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-htf-divergence-ema-cross-flip"


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _highest(values: deque[float]) -> float:
    return max(values)


def _lowest(values: deque[float]) -> float:
    return min(values)


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _EmaMacd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._macd_fast = ExponentialMovingAverage(fast)
        self._macd_slow = ExponentialMovingAverage(slow)
        self._macd_signal = ExponentialMovingAverage(signal)
        self.macd = 0.0
        self.signal = 0.0
        self.initialized = False

    def update(self, close: float) -> None:
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            return
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self.macd = macd_line
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return
        self.signal = float(self._macd_signal.value)
        self.initialized = True


def _find_divergence(src: float, prev_src: float, lower: float, upper: float) -> int | None:
    if src >= upper and prev_src < upper:
        return 1
    if src <= lower and prev_src > lower:
        return -1
    return None


class IchimokuHtfDivergenceEmaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    tenkan_period: PositiveInt = 27
    kijun_period: PositiveInt = 78
    senkou_span_b_period: PositiveInt = 156
    rsi_length: PositiveInt = 42
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    macd_fast: PositiveInt = 36
    macd_slow: PositiveInt = 78
    macd_signal: PositiveInt = 27
    ema_fast: PositiveInt = 150
    ema_slow: PositiveInt = 300
    ema_trend: PositiveInt = 600
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class IchimokuHtfDivergenceEmaCrossFlip(Strategy):
    """Ichimoku cloud, RSI, MACD, daily divergence and EMA cross flip.

    FMZ index 3938 (Advanced-Multi-Indicator-Multi-Dimensional-Trend-Cross-Quantitative-Strategy.md).
    Long when price above cloud, RSI>50, MACD bullish, daily RSI/MACD bullish divergence,
    above EMA200 and EMA50/100 cross up; short is symmetric. Source ``period: 3h``
    unsupported → ``1-HOUR-LAST-EXTERNAL`` with bar lengths ×3; HTF divergence via
    native daily bars. Review 2026-08-18: MACD uses EMA fast/slow/signal like Pine
    ``ta.macd``, not SMA.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next signal bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed
    signal bars; a breach cancels orders and latches reduce-only closes until
    actually flat.
    """

    def __init__(self, config: IchimokuHtfDivergenceEmaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        cap = max(
            int(config.senkou_span_b_period),
            int(config.ema_trend),
            int(config.kijun_period),
        ) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._macd = _EmaMacd(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._ema50: float | None = None
        self._ema100: float | None = None
        self._ema200: float | None = None
        self._prev_ema50: float | None = None
        self._prev_ema100: float | None = None
        self._daily_rsi = _WilderRsi(14)
        self._daily_macd = _EmaMacd(12, 26, 9)
        self._prev_daily_rsi: float | None = None
        self._prev_daily_macd: float | None = None
        self._htf_rsi_div = 0
        self._htf_macd_div = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._on_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._on_daily(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next signal bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signals is None:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        if signals["long"] and not is_long and not self._has_pending():
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short and not self._has_pending():
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _on_daily(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._daily_rsi.update(close)
        self._daily_macd.update(close)
        if not self._daily_rsi.initialized or not self._daily_macd.initialized:
            if self._daily_rsi.initialized:
                self._prev_daily_rsi = self._daily_rsi.value
            if self._daily_macd.initialized:
                self._prev_daily_macd = self._daily_macd.macd
            return
        rsi_val = self._daily_rsi.value
        macd_val = self._daily_macd.macd
        if self._prev_daily_rsi is not None:
            div = _find_divergence(
                rsi_val,
                self._prev_daily_rsi,
                float(self.config.rsi_oversold),
                float(self.config.rsi_overbought),
            )
            if div is not None:
                self._htf_rsi_div = div
        if self._prev_daily_macd is not None:
            div = _find_divergence(macd_val, self._prev_daily_macd, 0.0, 0.0)
            if div is not None:
                self._htf_macd_div = div
        self._prev_daily_rsi = rsi_val
        self._prev_daily_macd = macd_val

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        tenkan_len = int(self.config.tenkan_period)
        kijun_len = int(self.config.kijun_period)
        span_b_len = int(self.config.senkou_span_b_period)
        if len(self._highs) < span_b_len:
            return None

        tenkan = (_highest(deque(list(self._highs)[-tenkan_len:])) + _lowest(deque(list(self._lows)[-tenkan_len:]))) / 2.0
        kijun = (_highest(deque(list(self._highs)[-kijun_len:])) + _lowest(deque(list(self._lows)[-kijun_len:]))) / 2.0
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = (
            _highest(deque(list(self._highs)[-span_b_len:]))
            + _lowest(deque(list(self._lows)[-span_b_len:]))
        ) / 2.0

        self._rsi.update(close)
        self._macd.update(close)
        self._prev_ema50 = self._ema50
        self._prev_ema100 = self._ema100
        self._ema50 = _ema_next(self._ema50, close, int(self.config.ema_fast))
        self._ema100 = _ema_next(self._ema100, close, int(self.config.ema_slow))
        self._ema200 = _ema_next(self._ema200, close, int(self.config.ema_trend))

        if not (
            self._rsi.initialized
            and self._macd.initialized
            and self._ema50 is not None
            and self._ema100 is not None
            and self._ema200 is not None
            and self._prev_ema50 is not None
            and self._prev_ema100 is not None
        ):
            return None

        ema_cross_up = _crossed_over(self._prev_ema50, self._prev_ema100, self._ema50, self._ema100)
        ema_cross_down = _crossed_under(self._prev_ema50, self._prev_ema100, self._ema50, self._ema100)
        rsi_val = self._rsi.value
        macd_bull = self._macd.macd > self._macd.signal
        macd_bear = self._macd.macd < self._macd.signal
        htf_bull_div = self._htf_rsi_div == -1 or self._htf_macd_div == -1
        htf_bear_div = self._htf_rsi_div == 1 or self._htf_macd_div == 1

        long_cond = (
            close > senkou_a
            and close > senkou_b
            and rsi_val > 50.0
            and macd_bull
            and htf_bull_div
            and close > self._ema200
            and ema_cross_up
        )
        short_cond = (
            close < senkou_a
            and close < senkou_b
            and rsi_val < 50.0
            and macd_bear
            and htf_bear_div
            and close < self._ema200
            and ema_cross_down
        )
        result = {"long": long_cond, "short": short_cond}
        if not trade:
            return result
        return result

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float, *, close: bool = True) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        if close:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._pending_reversal = None
        self._exit_pending = False
