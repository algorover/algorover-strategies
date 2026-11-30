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


STRATEGY_SLUG = "three-sma-crossover-momentum"


class _SimpleMovingAverage:
    """Maintain a Pine-compatible simple moving average over closed bars."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque()
        self._sum = 0.0

    @property
    def value(self) -> float | None:
        if len(self._values) < self.period:
            return None
        return self._sum / self.period

    def update(self, value: float) -> float | None:
        self._values.append(value)
        self._sum += value
        if len(self._values) > self.period:
            self._sum -= self._values.popleft()
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self._sum = 0.0


class _PoweredKama:
    """Reproduce the source recursive powered KAMA and its flat-band flag."""

    def __init__(self, period: int, self_powered: bool) -> None:
        self.period = period
        self.self_powered = self_powered
        self._closes: deque[float] = deque(maxlen=period + 1)
        self._changes: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, close: float) -> tuple[float | None, bool | None]:
        previous_close = self._closes[-1] if self._closes else None
        if previous_close is not None:
            self._changes.append(abs(close - previous_close))
        self._closes.append(close)
        if len(self._closes) < self.period + 1 or len(self._changes) < self.period:
            return self.value, None

        denominator = sum(self._changes)
        efficiency_ratio = (
            abs(close - self._closes[0]) / denominator if denominator > 0.0 else 0.0
        )
        if self.self_powered:
            smoothing = (
                efficiency_ratio ** (1.0 / efficiency_ratio)
                if efficiency_ratio > 0.0
                else 0.0
            )
        else:
            smoothing = efficiency_ratio**2

        previous_value = self.value
        if previous_value is None:
            self.value = close
            return self.value, None
        self.value = smoothing * close + (1.0 - smoothing) * previous_value
        ratio = self.value / previous_value if previous_value != 0.0 else float("inf")
        return self.value, 0.999 < ratio < 1.001

    def reset(self) -> None:
        self._closes.clear()
        self._changes.clear()
        self.value = None


class _SignalState:
    """Evaluate source entry and close-all conditions for one closed bar."""

    def __init__(
        self,
        sma_fast_period: int,
        sma_medium_period: int,
        sma_slow_period: int,
        trend_sma_period: int,
        kama_period: int,
        self_powered: bool,
    ) -> None:
        self.fast_sma = _SimpleMovingAverage(sma_fast_period)
        self.medium_sma = _SimpleMovingAverage(sma_medium_period)
        self.slow_sma = _SimpleMovingAverage(sma_slow_period)
        self.trend_sma = _SimpleMovingAverage(trend_sma_period)
        self.kama = _PoweredKama(kama_period, self_powered)

    def update(self, close: float) -> tuple[bool, bool, bool]:
        """Return long entry, short entry, and close-all signals."""
        fast = self.fast_sma.update(close)
        medium = self.medium_sma.update(close)
        slow = self.slow_sma.update(close)
        trend = self.trend_sma.update(close)
        adaptive, is_flat = self.kama.update(close)

        if fast is None or medium is None or slow is None or trend is None:
            return False, False, False
        long_ordering = fast > medium > slow
        short_ordering = fast < medium < slow
        close_all = (short_ordering and trend < close) or (
            long_ordering and trend > close
        )
        if adaptive is None or is_flat is None:
            return False, False, close_all
        long_entry = long_ordering and trend < close and not is_flat and close > adaptive
        short_entry = short_ordering and trend > close and not is_flat and close < adaptive
        return long_entry, short_entry, close_all

    def reset(self) -> None:
        self.fast_sma.reset()
        self.medium_sma.reset()
        self.slow_sma.reset()
        self.trend_sma.reset()
        self.kama.reset()


class ThreeSmaCrossoverMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_fast_period: PositiveInt = 16
    sma_medium_period: PositiveInt = 36
    sma_slow_period: PositiveInt = 72
    trend_sma_period: PositiveInt = 100
    kama_period: PositiveInt = 50
    self_powered: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.14


class ThreeSmaCrossoverMomentum(Strategy):
    """Trade three-SMA ordering with the source trend and powered-KAMA filters.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    The legacy fixed ``trade_notional`` of 10000 maps to leverage 1 x order_fraction
    0.1 of the 100000 initial capital.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: ThreeSmaCrossoverMomentumConfig) -> None:
        super().__init__(config)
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
        self._last_close: float | None = None
        self._signals = _SignalState(
            sma_fast_period=config.sma_fast_period,
            sma_medium_period=config.sma_medium_period,
            sma_slow_period=config.sma_slow_period,
            trend_sma_period=config.trend_sma_period,
            kama_period=config.kama_period,
            self_powered=config.self_powered,
        )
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_entry, short_entry, close_all = self._update(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        if close_all:
            if in_position:
                self.cancel_all_orders(trade_id)
                self.close_all_positions(trade_id, reduce_only=True)
            return
        close = bar.close.as_double()
        if long_entry and not is_long:
            entry = (OrderSide.BUY, close)
        elif short_entry and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.cancel_all_orders(trade_id)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _update(self, bar: Bar) -> tuple[bool, bool, bool]:
        self._last_close = bar.close.as_double()
        return self._signals.update(self._last_close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._last_close = None
        self._signals.reset()
        self._exit_pending = False
        self._deferred_entry = None
