from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _ExponentialMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._alpha = 2.0 / (period + 1.0)
        self._count = 0
        self._seed_sum = 0.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        self._count += 1
        if self.value is None:
            self._seed_sum += close
            if self._count < self.period:
                return None
            self.value = self._seed_sum / self.period
            return self.value
        self.value = self._alpha * close + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._count = 0
        self._seed_sum = 0.0


class _SimpleMovingAverage:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> float | None:
        self._values.append(close)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._values.clear()


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows)
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs)
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


STRATEGY_SLUG = "dual-ma-psar-uptrend-long"


class DualMaPsarUptrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast: PositiveInt = 20
    ema_slow: PositiveInt = 40
    sma_fast: PositiveInt = 100
    sma_slow: PositiveInt = 200
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMaPsarUptrendLong(Strategy):
    """Dual EMA/SMA uptrend filter with PSAR stop entry and exit (long-only).

    FMZ index 5109 (Breakthrough-Moving-Average-Trend-Tracking-Strategy.md). Pine
    enters long when ``psar >= high`` and both EMA/SMA stacks are bullish; Pine arms
    ``strategy.entry(..., stop=psar)`` (fill when ``high >= psar``), not a market
    buy. Exits on ``psar <= low`` stop or ``breakdown`` when the stack flips bearish.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-20: arm PSAR stop entry/cancel like Pine (REAL_BUG).

    Managed runtime (V3): one long position sized by capital_fraction_decision
    against the Runtime exposure snapshot. PSAR stop, trailing PSAR level and
    breakdown exits latch a reduce-only exit (cancel orders, keep closing) until
    the account is actually flat with no pending orders; no entry on that path.
    """

    def __init__(self, config: DualMaPsarUptrendLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not config.psar_start <= config.psar_maximum:
            raise ValueError("psar_start must not exceed psar_maximum")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = _ExponentialMovingAverage(int(config.ema_fast))
        self._ema_slow = _ExponentialMovingAverage(int(config.ema_slow))
        self._sma_fast = _SimpleMovingAverage(int(config.sma_fast))
        self._sma_slow = _SimpleMovingAverage(int(config.sma_slow))
        self._psar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        self._stop_price: float | None = None
        self._armed_long_stop: float | None = None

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
        if self._exit_pending:
            self._latch_exit()
            if self._exit_pending:
                self._advance(bar, trade=False)
                return
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if (
            not is_long
            and self._armed_long_stop is not None
            and high >= self._armed_long_stop
        ):
            if self._enter(close):
                self._stop_price = self._armed_long_stop
                is_long = True

        signals = self._advance(bar, trade=True)

        if is_long and signals["stop_exit"]:
            self._stop_price = None
            self._latch_exit()
            return

        if is_long and signals["breakdown"]:
            self._stop_price = None
            self._latch_exit()
            return

        if is_long and self._stop_price is not None and bar.low.as_double() <= self._stop_price:
            self._stop_price = None
            self._latch_exit()
            return

        if is_long and signals["psar"] is not None:
            self._stop_price = float(signals["psar"])

        if not is_long and signals["long_arm"]:
            self._armed_long_stop = float(signals["psar"])
        elif not is_long:
            self._armed_long_stop = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ema_fast = self._ema_fast.update(close)
        ema_slow = self._ema_slow.update(close)
        sma_fast = self._sma_fast.update(close)
        sma_slow = self._sma_slow.update(close)
        psar = self._psar.update(high, low, close)

        ready = all(
            value is not None
            for value in (ema_fast, ema_slow, sma_fast, sma_slow, psar)
        )
        uptrend = False
        breakdown = False
        long_arm = False
        stop_exit = False
        if ready:
            assert ema_fast is not None and ema_slow is not None
            assert sma_fast is not None and sma_slow is not None
            assert psar is not None
            uptrend = ema_fast > ema_slow and sma_fast > sma_slow
            breakdown = not uptrend
            if trade:
                long_arm = psar >= high and uptrend
                stop_exit = psar <= low

        return {
            "long_arm": long_arm,
            "stop_exit": stop_exit,
            "breakdown": breakdown,
            "psar": psar,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._sma_fast.reset()
        self._sma_slow.reset()
        self._psar.reset()
        self._stop_price = None
        self._armed_long_stop = None
        self._exit_pending = False
