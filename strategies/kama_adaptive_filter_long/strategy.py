from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kama-adaptive-filter-long"


def pine_kama_value(
    *,
    src: float,
    prev_kama: float,
    closes: list[float],
    length: int,
    fast_length: int,
    slow_length: int,
) -> float:
    mom = abs(closes[-1] - closes[-1 - length])
    volatility = sum(abs(closes[i] - closes[i - 1]) for i in range(len(closes) - length, len(closes)))
    er = mom / volatility if volatility != 0.0 else 0.0
    fast_alpha = 2.0 / (fast_length + 1.0)
    slow_alpha = 2.0 / (slow_length + 1.0)
    sc = pow((er * (fast_alpha - slow_alpha)) + slow_alpha, 2.0)
    return sc * src + (1.0 - sc) * prev_kama


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.reset()

    def reset(self) -> None:
        self.value: float | None = None
        self.ep: float | None = None
        self.af = self.start
        self.rising: bool | None = None

    def update(self, high: float, low: float) -> float | None:
        if self.value is None:
            self.rising = True
            self.value = low
            self.ep = high
            self.af = self.start
            return self.value

        assert self.rising is not None and self.ep is not None and self.value is not None
        prev = self.value
        if self.rising:
            self.value = min(prev + self.af * (self.ep - prev), low)
            if high > self.ep:
                self.ep = high
                self.af = min(self.af + self.increment, self.maximum)
            if low < prev:
                self.rising = False
                self.value = self.ep
                self.ep = low
                self.af = self.start
        else:
            self.value = max(prev + self.af * (self.ep - prev), high)
            if low < self.ep:
                self.ep = low
                self.af = min(self.af + self.increment, self.maximum)
            if high > prev:
                self.rising = True
                self.value = self.ep
                self.ep = high
                self.af = self.start
        return self.value


class KamaAdaptiveFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kama_length: PositiveInt = 14
    kama_fast_length: PositiveInt = 2
    kama_slow_length: PositiveInt = 20
    entry_filter: PositiveFloat = 1.0
    exit_filter: PositiveFloat = 0.5
    use_kama_stop: bool = True
    use_atr_trailing_stop: bool = False
    use_psar_stop: bool = False
    atr_lookback: PositiveInt = 14
    atr_multiplier: PositiveFloat = 3.0
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_max: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class KamaAdaptiveFilterLong(Strategy):
    """KAMA delta filter entry with optional KAMA / PSAR / ATR exits (long-only).

    FMZ index 3599 — 基于自适应移动平均线的趋势跟踪策略Trend-Following-Strategy-Based-on-Adaptive-Moving-Average.md.
    Pine enters long when ``kama1delta > entryMAAF`` and closes via enabled stop modules.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Only KAMA1 drives signals; extra KAMA plots omitted.
    Review 2026-08-17: KAMA volatility uses Pine ``sum(abs(change), length)`` (was length-1);
    KAMA/PSAR/ATR exits process before the pending-order gate.

    Managed runtime: one long position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit
    closes reduce-only when a completed bar low breaches the percentage below the
    actual average fill, then latches (cancel open orders, keep closing) until flat
    with nothing pending; no entry is placed on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: KamaAdaptiveFilterLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.kama_length)
        self._closes: deque[float] = deque(maxlen=length + 3)
        self._kama = 0.0
        self._prev_kama: float | None = None
        self._kama_deltas: deque[float] = deque(maxlen=length)
        self._atr = AverageTrueRange(config.atr_lookback, ma_type=MovingAverageType.WILDER)
        self._psar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_max),
        )
        self._prev_psar: float | None = None
        self._trail_atr_low: float | None = None
        self._exit_pending = False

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
        if self._exit_pending or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )):
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return

        enter_long, exit_long = signals
        close = bar.close.as_double()

        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if enter_long and not is_long:
            self._enter(OrderSide.BUY, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_close = self._closes[-1] if self._closes else None
        self._closes.append(close)
        self._atr.update_raw(high, low, close)
        psar = self._psar.update(high, low)

        length = int(self.config.kama_length)
        if len(self._closes) <= length:
            return None

        closes = list(self._closes)
        self._kama = pine_kama_value(
            src=close,
            prev_kama=self._kama,
            closes=closes,
            length=length,
            fast_length=int(self.config.kama_fast_length),
            slow_length=int(self.config.kama_slow_length),
        )
        if self._prev_kama is None:
            self._prev_kama = self._kama
            return None

        kama_delta = self._kama - self._prev_kama
        self._kama_deltas.append(kama_delta)
        self._prev_kama = self._kama
        if len(self._kama_deltas) < length or not self._atr.initialized:
            return None

        entry_maaf = float(self.config.entry_filter) * pstdev(self._kama_deltas)
        exit_maaf = float(self.config.exit_filter) * pstdev(self._kama_deltas)
        enter_long = kama_delta > 0.0 and kama_delta > entry_maaf

        atr_low = low - float(self._atr.value) * float(self.config.atr_multiplier)
        if self._trail_atr_low is None:
            trail_atr_low = atr_low
        else:
            trail_atr_low = (
                atr_low if atr_low >= self._trail_atr_low else self._trail_atr_low
            )
        support_hit = low <= trail_atr_low
        if support_hit:
            trail_atr_low = atr_low
        self._trail_atr_low = trail_atr_low

        exit_long = False
        if (
            self.config.use_psar_stop
            and psar is not None
            and self._prev_psar is not None
            and prev_close is not None
        ):
            exit_long = exit_long or crossed_under(
                prev_close,
                self._prev_psar,
                close,
                psar,
            )
        self._prev_psar = psar
        if self.config.use_kama_stop:
            exit_long = exit_long or (
                kama_delta < 0.0 and abs(kama_delta) > exit_maaf
            )
        if self.config.use_atr_trailing_stop:
            exit_long = exit_long or support_hit

        if not trade:
            return (False, False)
        return enter_long, exit_long

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._kama = 0.0
        self._prev_kama = None
        self._kama_deltas.clear()
        self._atr.reset()
        self._psar.reset()
        self._prev_psar = None
        self._trail_atr_low = None
