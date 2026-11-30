from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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

STRATEGY_SLUG = "keltner-vstop-wae-confluence-flip"


def ema_next(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * previous


def rma_next(previous: float | None, value: float, period: int) -> float:
    if previous is None:
        return value
    return (value + (period - 1.0) * previous) / period


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + tr) / self.period
        self._prev_close = close

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._prev_close = None


class _VolatilityStop:
    """Pine QuarryLake vstop with fixed multiplier 1.5."""

    def __init__(self, length: int, multiplier: float = 1.5) -> None:
        self.multiplier = multiplier
        self.atr = _WilderAtr(length)
        self.value: float | None = None
        self.is_uptrend: bool | None = None
        self._maximum: float | None = None
        self._minimum: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.is_uptrend is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        maximum = max(self._maximum if self._maximum is not None else close, close)
        minimum = min(self._minimum if self._minimum is not None else close, close)
        self.atr.update(high, low, close)
        if not self.atr.initialized:
            self._maximum = maximum
            self._minimum = minimum
            return

        previous_uptrend = self.is_uptrend if self.is_uptrend is not None else True
        stop = (
            maximum - self.multiplier * self.atr.value
            if previous_uptrend
            else minimum + self.multiplier * self.atr.value
        )
        previous_stop = self.value if self.value is not None else stop
        candidate = max(previous_stop, stop) if previous_uptrend else min(previous_stop, stop)
        is_uptrend = close - candidate >= 0.0
        trend_changed = self.is_uptrend is not None and is_uptrend != previous_uptrend

        self._maximum = close if trend_changed else maximum
        self._minimum = close if trend_changed else minimum
        if trend_changed:
            assert self.atr.value is not None
            self.value = (
                self._maximum - self.multiplier * self.atr.value
                if is_uptrend
                else self._minimum + self.multiplier * self.atr.value
            )
        else:
            self.value = candidate
        self.is_uptrend = is_uptrend

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self.is_uptrend = None
        self._maximum = None
        self._minimum = None


class KeltnerVstopWaeConfluenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    keltner_period: PositiveInt = 200
    keltner_mult: PositiveInt = 5
    vstop_length: PositiveInt = 3
    wae_sensitivity: PositiveInt = 150
    wae_fast_length: PositiveInt = 20
    wae_slow_length: PositiveInt = 40
    wae_channel_length: PositiveInt = 20
    wae_bb_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KeltnerVstopWaeConfluenceFlip(Strategy):
    """Keltner breakout + volatility stop + WAE confluence flip.

    FMZ index 4786 (Cross-Cycle-Arbitrage-Strategy-Based-on-Multiple-Indicators.md).
    Long when close above KC upper, close above vstop, and WAE trendUp exceeds dead
    zone and BB width; short is symmetric below KC lower and vstop. Exits on KC band
    cross or vstop cross (Pine ``strategy.close``). Source ``period: 1h``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. When an opposite position is open or
    a signal exit was issued on the same bar, the close is sent reduce-only first and the
    new entry is deferred until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the executable source)
    closes when a completed bar breaches the percentage from the actual average entry
    price; it latches (cancel open orders, keep closing reduce-only) until actually flat
    with nothing pending.

    Changelog 2026-08-20: WAE ``DEAD_ZONE`` uses ``rma(tr, 100)`` not ``atr(100)``.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KeltnerVstopWaeConfluenceFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._price_ema: float | None = None
        self._range_ema: float | None = None
        self._vstop = _VolatilityStop(int(config.vstop_length))
        self._tr_rma: float | None = None
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._prev_macd: float | None = None
        self._wae_closes: deque[float] = deque(maxlen=int(config.wae_channel_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_vstop: float | None = None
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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hlc3 = (high + low + close) / 3.0
        period = int(self.config.keltner_period)

        self._price_ema = ema_next(self._price_ema, hlc3, period)
        self._range_ema = ema_next(self._range_ema, high - low, period)
        self._vstop.update(high=high, low=low, close=close)

        true_range = high - low
        if self._prev_close is not None:
            true_range = max(
                true_range,
                abs(high - self._prev_close),
                abs(low - self._prev_close),
            )
        self._tr_rma = rma_next(self._tr_rma, true_range, 100)

        self._fast_ema = ema_next(self._fast_ema, close, int(self.config.wae_fast_length))
        self._slow_ema = ema_next(self._slow_ema, close, int(self.config.wae_slow_length))
        macd = (self._fast_ema or close) - (self._slow_ema or close)
        prev_macd = self._prev_macd if self._prev_macd is not None else macd
        self._prev_macd = macd
        self._wae_closes.append(close)

        if (
            self._price_ema is None
            or self._range_ema is None
            or not self._vstop.initialized
            or self._tr_rma is None
            or len(self._wae_closes) < int(self.config.wae_channel_length)
        ):
            self._prev_close = close
            return None

        move = self._range_ema * float(self.config.keltner_mult)
        upper = self._price_ema + move
        lower = self._price_ema - move
        vstop = float(self._vstop.value)

        dead_zone = self._tr_rma * 3.7
        t1 = (macd - prev_macd) * float(self.config.wae_sensitivity)
        explosion = pstdev(self._wae_closes) * 2.0 * float(self.config.wae_bb_multiplier)
        trend_up = t1 if t1 >= 0.0 else 0.0
        trend_down = -t1 if t1 < 0.0 else 0.0
        wae_long = trend_up > dead_zone and trend_up > explosion
        wae_short = trend_down > dead_zone and trend_down > explosion

        kc_long = close > upper
        kc_short = close < lower
        vstop_long = close > vstop
        vstop_short = close < vstop

        prev_close = self._prev_close if self._prev_close is not None else close
        prev_upper = self._prev_upper if self._prev_upper is not None else upper
        prev_lower = self._prev_lower if self._prev_lower is not None else lower
        prev_vstop = self._prev_vstop if self._prev_vstop is not None else vstop

        kc_close_long = crossed_under(prev_close, prev_upper, close, upper)
        kc_close_short = crossed_over(prev_close, prev_lower, close, lower)
        vstop_close_long = crossed_under(prev_close, prev_vstop, close, vstop)
        vstop_close_short = crossed_over(prev_close, prev_vstop, close, vstop)

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_vstop = vstop

        signals = (kc_long, kc_short, kc_close_long or vstop_close_long, kc_close_short or vstop_close_short)
        if trade:
            self._trade(
                high, low, close,
                long_entry=kc_long and vstop_long and wae_long,
                short_entry=kc_short and vstop_short and wae_short,
                exit_long=kc_close_long or vstop_close_long,
                exit_short=kc_close_short or vstop_close_short,
            )
        return signals

    def _trade(
        self,
        high: float,
        low: float,
        close: float,
        *,
        long_entry: bool,
        short_entry: bool,
        exit_long: bool,
        exit_short: bool,
    ) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        closing = False
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
            closing = True
        if is_short and exit_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
            closing = True

        if long_entry and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short, closing=closing)
        elif short_entry and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long, closing=closing)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool, closing: bool) -> None:
        if opposite_open or closing:
            # A close is in flight or needed; open only once actually flat.
            self._deferred_entry = (side, price)
            if opposite_open:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; restart-safe (read from cache)."""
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
        # Compare scaled by 100 so an exact touch of the percent level is not missed.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._price_ema = None
        self._range_ema = None
        self._vstop.reset()
        self._tr_rma = None
        self._fast_ema = None
        self._slow_ema = None
        self._prev_macd = None
        self._wae_closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_vstop = None
        self._exit_pending = False
        self._deferred_entry = None
