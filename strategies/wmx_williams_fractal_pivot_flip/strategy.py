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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _WmxFractalPivot:
    """WMX Williams fractals on close with ``valuewhen(..., occurrence=3)`` pivots."""

    def __init__(self, *, periods: int, valuewhen_occurrence: int = 3) -> None:
        self._periods = periods
        self._occurrence = valuewhen_occurrence
        self._closes: deque[float] = deque(maxlen=periods + 7)
        self._prev_up_fractal = False
        self._prev_dn_fractal = False
        self._u_triggers: deque[float] = deque(maxlen=32)
        self._l_triggers: deque[float] = deque(maxlen=32)
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_u_level: float | None = None
        self._prev_l_level: float | None = None

    @staticmethod
    def _up_fractal(values: list[float], n: int) -> bool:
        if len(values) <= n + 6:
            return False
        center = values[-(n + 1)]

        def left(offset: int) -> float:
            return values[-(n + 1 + offset)]

        def right(offset: int) -> float:
            return values[-(n + 1 - offset)]

        pattern0 = (
            left(2) < center
            and left(1) < center
            and right(1) < center
            and right(2) < center
        )
        pattern1 = (
            left(3) < center
            and left(2) < center
            and left(1) == center
            and right(1) < center
            and right(2) < center
        )
        pattern2 = (
            left(4) < center
            and left(3) < center
            and left(2) == center
            and left(1) <= center
            and right(1) < center
            and right(2) < center
        )
        pattern3 = (
            left(5) < center
            and left(4) < center
            and left(3) == center
            and left(2) == center
            and left(1) <= center
            and right(1) < center
            and right(2) < center
        )
        pattern4 = (
            left(6) < center
            and left(5) < center
            and left(4) == center
            and left(3) <= center
            and left(2) == center
            and left(1) <= center
            and right(1) < center
            and right(2) < center
        )
        return pattern0 or pattern1 or pattern2 or pattern3 or pattern4

    @staticmethod
    def _dn_fractal(values: list[float], n: int) -> bool:
        if len(values) <= n + 6:
            return False
        center = values[-(n + 1)]

        def left(offset: int) -> float:
            return values[-(n + 1 + offset)]

        def right(offset: int) -> float:
            return values[-(n + 1 - offset)]

        pattern0 = (
            left(2) > center
            and left(1) > center
            and right(1) > center
            and right(2) > center
        )
        pattern1 = (
            left(3) > center
            and left(2) > center
            and left(1) == center
            and right(1) > center
            and right(2) > center
        )
        pattern2 = (
            left(4) > center
            and left(3) > center
            and left(2) == center
            and left(1) >= center
            and right(1) > center
            and right(2) > center
        )
        pattern3 = (
            left(5) > center
            and left(4) > center
            and left(3) == center
            and left(2) == center
            and left(1) >= center
            and right(1) > center
            and right(2) > center
        )
        pattern4 = (
            left(6) > center
            and left(5) > center
            and left(4) == center
            and left(3) >= center
            and left(2) == center
            and left(1) >= center
            and right(1) > center
            and right(2) > center
        )
        return pattern0 or pattern1 or pattern2 or pattern3 or pattern4

    def _valuewhen_level(self, triggers: deque[float]) -> float | None:
        need = self._occurrence + 1
        if len(triggers) < need:
            return None
        return triggers[-need]

    def update(self, *, open_: float, close: float) -> tuple[bool, bool]:
        self._closes.append(close)
        closes = list(self._closes)
        n = self._periods
        up_fractal = self._up_fractal(closes, n)
        dn_fractal = self._dn_fractal(closes, n)

        if up_fractal != self._prev_up_fractal:
            self._u_triggers.append(close)
        if dn_fractal != self._prev_dn_fractal:
            self._l_triggers.append(close)

        u_level = self._valuewhen_level(self._u_triggers)
        l_level = self._valuewhen_level(self._l_triggers)

        long_signal = False
        short_signal = False
        if (
            l_level is not None
            and self._prev_close is not None
            and self._prev_l_level is not None
            and self._prev_open is not None
        ):
            long_signal = _crossed_over(
                self._prev_close,
                self._prev_l_level,
                close,
                l_level,
            ) and close > open_
        if (
            u_level is not None
            and self._prev_close is not None
            and self._prev_u_level is not None
            and self._prev_open is not None
        ):
            short_signal = _crossed_under(
                self._prev_close,
                self._prev_u_level,
                close,
                u_level,
            ) and close < open_

        self._prev_up_fractal = up_fractal
        self._prev_dn_fractal = dn_fractal
        self._prev_close = close
        self._prev_open = open_
        self._prev_u_level = u_level
        self._prev_l_level = l_level
        return long_signal, short_signal

    def reset(self) -> None:
        self._closes.clear()
        self._prev_up_fractal = False
        self._prev_dn_fractal = False
        self._u_triggers.clear()
        self._l_triggers.clear()
        self._prev_close = None
        self._prev_open = None
        self._prev_u_level = None
        self._prev_l_level = None


STRATEGY_SLUG = "wmx-williams-fractal-pivot-flip"


class WmxWilliamsFractalPivotFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fractal_periods: PositiveInt = 2
    valuewhen_occurrence: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class WmxWilliamsFractalPivotFlip(Strategy):
    """Close fractal pivot cross flips with candle-body confirmation.

    FMZ index 5302 (WMX-Williams-Fractals-Reversal-Pivot-Strategy.md). Executable Pine
    applies WMX fractals to ``close``; ``U/L`` from ``valuewhen(..., occurrence=3)`` on
    fractal transitions; long on ``crossover(close,L) and close>open``; short on
    ``crossunder(close,U) and close<open``. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine percent-of-equity sizing.

    Strategy Refactor V3: opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the source percent-of-equity
    ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A reversal closes
    reduce-only first and opens the new side in ``on_position_closed`` once the account is
    flat with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual average
    entry, then latches until flat with nothing pending.
    """

    def __init__(self, config: WmxWilliamsFractalPivotFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivot = _WmxFractalPivot(
            periods=int(config.fractal_periods),
            valuewhen_occurrence=int(config.valuewhen_occurrence),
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        closing = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if not (closing and signals.get("exit_blocks_entry", False)):
            holds_long = is_long and not closing
            holds_short = is_short and not closing
            if signals["long"] and not holds_long:
                side = OrderSide.BUY
            elif signals["short"] and not holds_short:
                side = OrderSide.SELL
        if in_position and (closing or side is not None):
            # Close reduce-only first; a new position opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool]:
        long_sig, short_sig = self._advance(bar, trade=True)
        return {"long": long_sig, "short": short_sig, "exit_long": False, "exit_short": False}

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        long_sig, short_sig = self._pivot.update(
            open_=bar.open.as_double(),
            close=bar.close.as_double(),
        )
        if not trade:
            return False, False
        return long_sig, short_sig

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._pivot.reset()
        self._exit_pending = False
        self._deferred_entry = None
