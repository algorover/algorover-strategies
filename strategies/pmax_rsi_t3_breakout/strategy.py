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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PmaxLine:
    """Track the stateful PMax line and report T3 crossings."""

    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.long_stop: float | None = None
        self.short_stop: float | None = None
        self.direction = 1
        self.pmax: float | None = None
        self.previous_t3: float | None = None

    def update(self, t3: float, atr: float) -> tuple[bool, bool]:
        raw_long_stop = t3 - self.multiplier * atr
        raw_short_stop = t3 + self.multiplier * atr
        previous_long = self.long_stop if self.long_stop is not None else raw_long_stop
        previous_short = self.short_stop if self.short_stop is not None else raw_short_stop

        long_stop = max(raw_long_stop, previous_long) if t3 > previous_long else raw_long_stop
        short_stop = min(raw_short_stop, previous_short) if t3 < previous_short else raw_short_stop

        if self.direction == -1 and t3 > previous_short:
            direction = 1
        elif self.direction == 1 and t3 < previous_long:
            direction = -1
        else:
            direction = self.direction

        pmax = long_stop if direction == 1 else short_stop
        crossed_above = (
            self.pmax is not None
            and self.previous_t3 is not None
            and t3 > pmax
            and self.previous_t3 <= self.pmax
        )
        crossed_below = (
            self.pmax is not None
            and self.previous_t3 is not None
            and t3 < pmax
            and self.previous_t3 >= self.pmax
        )

        self.long_stop = long_stop
        self.short_stop = short_stop
        self.direction = direction
        self.pmax = pmax
        self.previous_t3 = t3
        return crossed_above, crossed_below

    def reset(self) -> None:
        self.long_stop = None
        self.short_stop = None
        self.direction = 1
        self.pmax = None
        self.previous_t3 = None


class _PmaxRsiT3Signal:
    """Reproduce the Pine RSI-range ATR, six-stage T3, and PMax signal."""

    def __init__(
        self,
        rsi_length: int,
        atr_length: int,
        atr_multiplier: float,
        t3_length: int,
        volume_factor: float,
    ) -> None:
        self.rsi_length = rsi_length
        self.atr_length = atr_length
        self.volume_factor = volume_factor
        self.previous_close: float | None = None
        self.previous_rsi: float | None = None
        self.average_up = 0.0
        self.average_down = 0.0
        self.gains: deque[float] = deque(maxlen=rsi_length)
        self.losses: deque[float] = deque(maxlen=rsi_length)
        self.true_ranges: deque[float] = deque(maxlen=atr_length)
        self.t3_emas = [ExponentialMovingAverage(t3_length) for _ in range(6)]
        self.pmax = _PmaxLine(atr_multiplier)

    @staticmethod
    def _rsi(average_up: float, average_down: float) -> float | None:
        if average_down == 0.0:
            return 100.0 if average_up > 0.0 else None
        ratio = average_up / average_down
        return 100.0 - 100.0 / (1.0 + ratio)

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool]:
        previous_close = self.previous_close
        if previous_close is None:
            gain = 0.0
            loss = 0.0
        else:
            change = close - previous_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)

        alpha = 1.0 / self.rsi_length
        self.average_up = alpha * gain + (1.0 - alpha) * self.average_up
        self.average_down = alpha * loss + (1.0 - alpha) * self.average_down
        self.gains.append(gain)
        self.losses.append(loss)
        rsi = self._rsi(self.average_up, self.average_down)

        if rsi is not None:
            stage_value = rsi
            for indicator in self.t3_emas:
                indicator.update_raw(stage_value)
                stage_value = indicator.value

        result = (False, False)
        if previous_close is not None and len(self.gains) == self.rsi_length:
            simple_up = sum(self.gains) / self.rsi_length
            simple_down = sum(self.losses) / self.rsi_length
            up_high = max(high - previous_close, 0.0)
            down_high = max(previous_close - high, 0.0)
            up_low = max(low - previous_close, 0.0)
            down_low = max(previous_close - low, 0.0)
            rsi_high = self._rsi(
                (simple_up * (self.rsi_length - 1) + up_high) / self.rsi_length,
                (simple_down * (self.rsi_length - 1) + down_high) / self.rsi_length,
            )
            rsi_low = self._rsi(
                (simple_up * (self.rsi_length - 1) + up_low) / self.rsi_length,
                (simple_down * (self.rsi_length - 1) + down_low) / self.rsi_length,
            )
            if rsi_high is not None and rsi_low is not None and self.previous_rsi is not None:
                true_range = max(
                    rsi_high - rsi_low,
                    abs(rsi_high - self.previous_rsi),
                    abs(rsi_low - self.previous_rsi),
                )
                self.true_ranges.append(true_range)

            if len(self.true_ranges) == self.atr_length and all(
                indicator.initialized for indicator in self.t3_emas
            ):
                atr = sum(self.true_ranges) / self.atr_length
                factor = self.volume_factor
                c1 = -(factor**3)
                c2 = 3.0 * factor**2 + 3.0 * factor**3
                c3 = -6.0 * factor**2 - 3.0 * factor - 3.0 * factor**3
                c4 = 1.0 + 3.0 * factor + factor**3 + 3.0 * factor**2
                t3 = (
                    c1 * self.t3_emas[5].value
                    + c2 * self.t3_emas[4].value
                    + c3 * self.t3_emas[3].value
                    + c4 * self.t3_emas[2].value
                )
                result = self.pmax.update(t3, atr)

        self.previous_close = close
        if rsi is not None:
            self.previous_rsi = rsi
        return result

    def reset(self) -> None:
        self.previous_close = None
        self.previous_rsi = None
        self.average_up = 0.0
        self.average_down = 0.0
        self.gains.clear()
        self.losses.clear()
        self.true_ranges.clear()
        for indicator in self.t3_emas:
            indicator.reset()
        self.pmax.reset()


STRATEGY_SLUG = "pmax-rsi-t3-breakout"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PmaxRsiT3BreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_multiplier: PositiveFloat = 3.0
    t3_length: PositiveInt = 8
    volume_factor: PositiveFloat = 0.7
    atr_length: PositiveInt = 10
    rsi_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PmaxRsiT3Breakout(Strategy):
    """Reverse between long and short when RSI-based T3 crosses PMax.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy 30% of account balance maps to ``order_fraction``
    0.3 at leverage 1). An opposite cross closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: PmaxRsiT3BreakoutConfig) -> None:
        super().__init__(config)
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = _PmaxRsiT3Signal(
            rsi_length=config.rsi_length,
            atr_length=config.atr_length,
            atr_multiplier=config.atr_multiplier,
            t3_length=config.t3_length,
            volume_factor=config.volume_factor,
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
        long_sig, short_sig = self._signals(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        return self._update(bar)

    def _update(self, bar: Bar) -> tuple[bool, bool]:
        return self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._exit_pending = False
        self._deferred_entry = None
        self.signal.reset()
