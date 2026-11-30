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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def wilder_rma_step(prev: float | None, value: float, period: int, count: int) -> float:
    if prev is None:
        return value
    if count < period:
        return prev
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "multifactor-adx-trend-long"


class MultifactorAdxTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 8
    slow_ma_period: PositiveInt = 21
    adx_period: PositiveInt = 10
    adx_threshold: PositiveFloat = 30.0
    trendscore_from: PositiveInt = 10
    trendscore_to: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 0.02
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultifactorAdxTrendLong(Strategy):
    """ADX-filtered SMA trend long with percent stop (default trend module only).

    FMZ index 3831 (多因子策略Multi-factor-Strategy.md). Pine defaults enable only the
    trend leg (``bolTS=true``, ``bolOS=false``, ``bolBO=false``, ``strStrategy=Long``).
    Long when ADX trend filter active and SMA/open filters align; close on bearish SMA
    filter; stop at ``stop_loss_pct`` from average entry. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): one long position sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot. The
    ``stop_loss_pct`` (fraction) stop is recomputed on every completed bar from the
    actual position ``avg_px_open`` (previously it was read right after submission,
    before any fill, and could stay unset); it cancels open orders and latches
    reduce-only closing until flat, with no entry on that path.
    """

    def __init__(self, config: MultifactorAdxTrendLongConfig) -> None:
        super().__init__(config)
        if config.fast_ma_period >= config.slow_ma_period:
            raise ValueError("fast_ma_period must be less than slow_ma_period")
        if config.trendscore_from > config.trendscore_to:
            raise ValueError("trendscore_from must be <= trendscore_to")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction exposure envelope must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1 (fraction)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = max(int(config.slow_ma_period), int(config.adx_period), int(config.trendscore_to)) + 5
        self._closes: deque[float] = deque(maxlen=history)
        self._opens: deque[float] = deque(maxlen=history)
        self._highs: deque[float] = deque(maxlen=history)
        self._lows: deque[float] = deque(maxlen=history)
        self._adx_values: deque[float] = deque(maxlen=int(config.adx_period) + 5)
        self._tr_rma: float | None = None
        self._plus_rma: float | None = None
        self._minus_rma: float | None = None
        self._dx_rma: float | None = None
        self._tr_count = 0
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(bar.low.as_double())):
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            return
        if signals is None or self._has_pending():
            return
        open_long, close_long, _ = signals
        close = bar.close.as_double()
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        if open_long and not is_long:
            self._enter(OrderSide.BUY, close)

    def _sma(self, period: int) -> float | None:
        if len(self._closes) < period:
            return None
        window = list(self._closes)[-period:]
        return sum(window) / period

    def _trendscore(self) -> int | None:
        if len(self._closes) <= int(self.config.trendscore_to):
            return None
        closes = list(self._closes)
        current = closes[-1]
        total = 0
        for offset in range(int(self.config.trendscore_from), int(self.config.trendscore_to) + 1):
            total += 1 if current >= closes[-1 - offset] else -1
        return total

    def _int_trend(self) -> int:
        if len(self._adx_values) < 4:
            return 0
        adx_now = self._adx_values[-1]
        adx_prev = self._adx_values[-2]
        adx_prior_max = max(list(self._adx_values)[-4:-1])
        adx_growing = adx_now > adx_prior_max
        score = self._trendscore()
        if score is None:
            return 0
        span = int(self.config.trendscore_to) - int(self.config.trendscore_from)
        direction = 1 if score > span else -1 if score < -span else 0
        threshold = float(self.config.adx_threshold)
        if adx_now >= threshold and adx_prev >= threshold and adx_growing:
            return direction
        return 0

    def _update_adx(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None or self._prev_high is None or self._prev_low is None:
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        period = int(self.config.adx_period)
        self._tr_count += 1
        self._tr_rma = wilder_rma_step(self._tr_rma, tr, period, self._tr_count)
        self._plus_rma = wilder_rma_step(self._plus_rma, plus_dm, period, self._tr_count)
        self._minus_rma = wilder_rma_step(self._minus_rma, minus_dm, period, self._tr_count)
        if self._tr_rma is None or self._tr_rma == 0.0 or self._plus_rma is None or self._minus_rma is None:
            return
        if self._tr_count < period:
            return
        plus = 100.0 * self._plus_rma / self._tr_rma
        minus = 100.0 * self._minus_rma / self._tr_rma
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        self._dx_rma = wilder_rma_step(self._dx_rma, dx, period, len(self._adx_values) + 1)
        if self._dx_rma is not None and len(self._adx_values) + 1 >= period:
            self._adx_values.append(self._dx_rma)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_adx(high, low, close)
        self._opens.append(open_px)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        fast = self._sma(int(self.config.fast_ma_period))
        slow = self._sma(int(self.config.slow_ma_period))
        if fast is None or slow is None or len(self._closes) < 3:
            return None

        prior_close = self._closes[-2]
        prior_open = self._opens[-2]
        prior_high = self._highs[-2]
        prior_low = self._lows[-2]
        prior_hl2 = (prior_high + prior_low) / 2.0

        trend_lo = fast > slow and close > fast
        trend_lc = fast < slow and close < fast
        filter_open = prior_close > prior_hl2
        filter_close = prior_close < prior_hl2 and prior_open > prior_hl2
        int_trend = self._int_trend()

        open_long = int_trend != 0 and trend_lo and filter_open
        close_long = trend_lc and filter_close
        stop_hit = False  # the loss stop is evaluated from avg_px_open in on_bar

        if not trade:
            return None
        return open_long, close_long, stop_hit

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel open orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _stop_hit(self, low: float) -> bool:
        """Long percent stop from the actual average fill; a missing record fails closed."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # stop_loss_pct is a fraction (0.02 = 2%) in this strategy.
        return low <= entry * (1.0 - float(self.config.stop_loss_pct))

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
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._adx_values.clear()
        self._tr_rma = None
        self._plus_rma = None
        self._minus_rma = None
        self._dx_rma = None
        self._tr_count = 0
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._exit_pending = False
