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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-ema-stack-filter-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class IchimokuEmaStackFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 21
    slow_ma_length: PositiveInt = 26
    tenkan_length: PositiveInt = 9
    kijun_length: PositiveInt = 26
    senkou_b_length: PositiveInt = 52
    rsi_length: PositiveInt = 14
    obv_sma_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class IchimokuEmaStackFilterLong(Strategy):
    """Ichimoku span cross or OBV/RSI filter with EMA-stack momentum entries (long only).

    FMZ index 3263 (Multi-factor-Quantitative-Trading-Strategy.md). Executable Pine
    defaults ``is_short_enable=0``. Long when ``(crossover(close,senkou_span_a) or is_up)``
    and stacked EMA8-55 / RSI40-70 / Stoch<80 filters pass from flat. Exits on fast/slow
    MA cross under, close under senkou_span_b, or EMA/RSI/Stoch exit bundle. ADX/DMI
    computed but unused. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: align ``is_up`` fast MA trend with Pine ``sma(close[1])`` /
    ``sma(close[3])`` offsets (was using current-bar SMA window).

    Managed runtime contract (V3): one long netting position sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. The
    added ``stop_loss_pct`` is checked from the actual average fill on completed
    bars; a breach cancels orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: IchimokuEmaStackFilterLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_length))
        self._senkou_b = SimpleMovingAverage(int(config.senkou_b_length))
        self._tenkan = SimpleMovingAverage(int(config.tenkan_length))
        self._kijun = SimpleMovingAverage(int(config.kijun_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=6)
        self._ema8 = ExponentialMovingAverage(8)
        self._ema13 = ExponentialMovingAverage(13)
        self._ema21 = ExponentialMovingAverage(21)
        self._ema34 = ExponentialMovingAverage(34)
        self._ema55 = ExponentialMovingAverage(55)
        self._closes: deque[float] = deque(maxlen=max(int(config.senkou_b_length), 60) + 10)
        self._close_lag: deque[float] = deque(maxlen=6)
        self._obv = 0.0
        self._obv_hist: deque[float] = deque(maxlen=6)
        self._obv_sma = SimpleMovingAverage(int(config.obv_sma_length))
        self._stoch_closes: deque[float] = deque(maxlen=20)
        self._stoch_highs: deque[float] = deque(maxlen=20)
        self._stoch_lows: deque[float] = deque(maxlen=20)
        self._prev_close: float | None = None
        self._prev_senkou_a: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_senkou_b: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long and state["exit_long"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and state["enter_long"]:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        prev_senkou_a = self._prev_senkou_a
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        prev_senkou_b = self._prev_senkou_b
        self._closes.append(close)
        self._close_lag.append(close)
        self._stoch_closes.append(close)
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        if prev_close is not None:
            delta = close - prev_close
            if delta > 0:
                self._obv += volume
            elif delta < 0:
                self._obv -= volume
        self._obv_hist.append(self._obv)
        self._obv_sma.update_raw(self._obv)
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        self._senkou_b.update_raw(close)
        hl_mid = (high + low) / 2.0
        self._tenkan.update_raw(hl_mid)
        self._kijun.update_raw(hl_mid)
        self._rsi.update_raw(close)
        if self._rsi.initialized:
            self._rsi_hist.append(float(self._rsi.value))
        for ema in (self._ema8, self._ema13, self._ema21, self._ema34, self._ema55):
            ema.update_raw(close)
        if (
            not self._fast_ma.initialized
            or not self._slow_ma.initialized
            or not self._senkou_b.initialized
            or not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._rsi.initialized
            or not self._ema55.initialized
            or not self._obv_sma.initialized
        ):
            self._commit_prev(close)
            return None
        tenkan = float(self._tenkan.value)
        kijun = float(self._kijun.value)
        senkou_a = (tenkan + kijun) / 2.0
        senkou_b = float(self._senkou_b.value)
        fast_ma = float(self._fast_ma.value)
        slow_ma = float(self._slow_ma.value)
        rsi = float(self._rsi.value)
        k_fast = self._stoch_k()
        if k_fast is None or len(self._close_lag) < 4 or len(self._obv_hist) < 4:
            self._commit_prev(close, senkou_a, fast_ma, slow_ma, senkou_b)
            return None
        closes = list(self._close_lag)
        ema_stack_long = (
            self._ema8.value > self._ema13.value > self._ema21.value > self._ema34.value > self._ema55.value
        )
        long_rsi = 40.0 < rsi < 70.0
        long_stoch = k_fast < 80.0
        long_condition = ema_stack_long and long_rsi and long_stoch
        is_up = self._is_up(close, fast_ma, rsi)
        span_cross = (
            prev_close is not None
            and prev_senkou_a is not None
            and _crossed_over(prev_close, prev_senkou_a, close, senkou_a)
        )
        enter_long = (span_cross or is_up) and long_condition
        exit_ema = self._ema13.value < self._ema55.value
        exit_rsi = rsi > 70.0
        exit_stoch = k_fast > 95.0
        exit_bundle = exit_ema or exit_rsi or exit_stoch
        ma_cross_down = (
            prev_fast is not None
            and prev_slow is not None
            and _crossed_under(prev_fast, prev_slow, fast_ma, slow_ma)
        )
        span_b_cross_down = (
            prev_close is not None
            and prev_senkou_b is not None
            and _crossed_under(prev_close, prev_senkou_b, close, senkou_b)
        )
        exit_long = ma_cross_down or span_b_cross_down or exit_bundle
        self._commit_prev(close, senkou_a, fast_ma, slow_ma, senkou_b)
        return {"enter_long": enter_long, "exit_long": exit_long}

    def _is_up(self, close: float, fast_ma: float, rsi: float) -> bool:
        closes = list(self._close_lag)
        obvs = list(self._obv_hist)
        rsi_hist = list(self._rsi_hist)
        if len(closes) < 4 or len(obvs) < 4 or len(rsi_hist) < 4:
            return False
        price_is_up = closes[-2] > closes[-4]
        price_cross = close > fast_ma
        fl = int(self.config.fast_ma_length)
        if len(self._closes) < fl + 3:
            return False
        cl = list(self._closes)
        sma1 = sum(cl[-2 - i] for i in range(fl)) / fl
        sma3 = sum(cl[-4 - i] for i in range(fl)) / fl
        fast_ma_up = sma1 > sma3
        rsi_trend_up = rsi_hist[-2] > rsi_hist[-4]
        rsi_upper = rsi > 50.0
        obv_trend = obvs[-2] > obvs[-4] and self._obv > float(self._obv_sma.value)
        return price_is_up and price_cross and fast_ma_up and rsi_trend_up and rsi_upper and obv_trend

    def _stoch_k(self) -> float | None:
        length = 14
        if len(self._stoch_closes) < length:
            return None
        closes = list(self._stoch_closes)[-length:]
        highs = list(self._stoch_highs)[-length:]
        lows = list(self._stoch_lows)[-length:]
        lo = min(lows)
        hi = max(highs)
        if hi <= lo:
            return 50.0
        return 100.0 * (closes[-1] - lo) / (hi - lo)

    def _commit_prev(
        self,
        close: float,
        senkou_a: float | None = None,
        fast_ma: float | None = None,
        slow_ma: float | None = None,
        senkou_b: float | None = None,
    ) -> None:
        self._prev_close = close
        if senkou_a is not None:
            self._prev_senkou_a = senkou_a
        if fast_ma is not None:
            self._prev_fast = fast_ma
        if slow_ma is not None:
            self._prev_slow = slow_ma
        if senkou_b is not None:
            self._prev_senkou_b = senkou_b

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    # ------------------------------------------------------------ V3 openings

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._senkou_b.reset()
        self._tenkan.reset()
        self._kijun.reset()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._ema8.reset()
        self._ema13.reset()
        self._ema21.reset()
        self._ema34.reset()
        self._ema55.reset()
        self._obv_sma.reset()
        self._closes.clear()
        self._close_lag.clear()
        self._obv_hist.clear()
        self._stoch_closes.clear()
        self._stoch_highs.clear()
        self._stoch_lows.clear()
        self._obv = 0.0
        self._prev_close = None
        self._prev_senkou_a = None
        self._prev_fast = None
        self._prev_slow = None
        self._prev_senkou_b = None
        self._exit_pending = False
