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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-macd-mtf-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class _PineSupertrend:
    """Pine v5 ta.supertrend(factor, atrPeriod)."""

    def __init__(self, period: int, factor: float) -> None:
        self.period = period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_supertrend is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return direction

    def reset(self) -> None:
        self.__init__(self.period, self.factor)


class _MacdHistogram:
    """Pine ta.macd(close, fast, slow, signal) histogram on lower-TF bars."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = ExponentialMovingAverage(fast)
        self._slow = ExponentialMovingAverage(slow)
        self._signal = ExponentialMovingAverage(signal)
        self.hist: float | None = None

    def update(self, close: float) -> float | None:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return None
        macd = self._fast.value - self._slow.value
        self._signal.update_raw(macd)
        if not self._signal.initialized:
            return None
        self.hist = macd - self._signal.value
        return self.hist

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.hist = None


class SupertrendMacdMtfFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    atr_period: PositiveInt = 7
    supertrend_factor: PositiveFloat = 1.0
    macd_fast: PositiveInt = 3
    macd_slow: PositiveInt = 10
    macd_signal: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendMacdMtfFlip(Strategy):
    """SuperTrend direction flip filtered by lower-TF MACD histogram.

    FMZ index 3608 (Samsuga-SuperTrend-MACD-Strategy.md). Chart SuperTrend on
    ``period: 1h``; MACD histogram from ``request.security(..., \"30\", ...)``.
    Long when ``direction[1] > direction`` and hist > 0; short when
    ``direction[1] < direction`` and hist < 0; closes opposite leg first.
    Pine ``lookahead_on`` repainting is not replicated — uses last completed
    30-minute bar histogram. Managed ``order_fraction`` sizing replaces Pine 100% equity.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: SupertrendMacdMtfFlipConfig) -> None:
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
        self.macd_bar_type = _derive_bar_type(config.instrument_id, config.macd_bar_spec)
        self._supertrend = _PineSupertrend(int(config.atr_period), float(config.supertrend_factor))
        self._macd = _MacdHistogram(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._prev_direction: int | None = None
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
        self.request_bars(self.macd_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.macd_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.macd_bar_type:
            self._macd.update(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance_main(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.macd_bar_type:
            self._macd.update(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance_main(bar, trade=True)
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
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif short_sig and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _advance_main(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        direction = self._supertrend.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if direction is None or self._prev_direction is None:
            if direction is not None:
                self._prev_direction = direction
            return None
        prev = self._prev_direction
        self._prev_direction = direction
        hist = self._macd.hist
        if hist is None:
            return None
        long_condition = prev > direction
        short_condition = prev < direction
        long_sig = long_condition and hist > 0.0
        short_sig = short_condition and hist < 0.0
        if not trade:
            return None
        return long_sig, short_sig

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
        self.unsubscribe_bars(self.macd_bar_type)

    def on_reset(self) -> None:
        self._supertrend.reset()
        self._macd.reset()
        self._prev_direction = None
        self._exit_pending = False
        self._deferred_entry = None
