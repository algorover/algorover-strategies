from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ssl_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_high, sma_low
    return hlv, sma_low, sma_high


STRATEGY_SLUG = "ssl-high-low-breakout-flip"


class SslHighLowBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 25
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SslHighLowBreakoutFlip(Strategy):
    """SSL channel high/low breakout flip.

    FMZ index 5651 (Oscillating-Channel-Breakout-Strategy.md). Long when ``sslUp >
    sslDown`` and ``crossover(high, sslUp)``; exit on ``crossunder(sslUp, sslDown)``.
    Short when ``sslDown > sslUp`` and ``crossunder(low, sslUp)``; exit on
    ``crossunder(sslDown, sslUp)``. Executable Pine also opens long on shortCondition
    (duplicate entry id) — preserved. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The previous port submitted the short entry and the duplicate long entry as two
    same-bar market orders; V3 applies their net result instead (from flat: no
    position; from long: reverse to short; from short: close). A position change against
    an open position closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. A V3 ``stop_loss_pct`` from the
    actual average fill is checked on completed bars; a hit (or a net position without a
    strategy position record after a restart) latches cancel + reduce-only close until
    flat with nothing pending.
    """

    def __init__(self, config: SslHighLowBreakoutFlipConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_high = SimpleMovingAverage(int(config.ssl_period))
        self._sma_low = SimpleMovingAverage(int(config.ssl_period))
        self._hlv = 0
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._prev_ssl_up = 0.0
        self._prev_ssl_down = 0.0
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
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        current = 1 if is_long else -1 if is_short else 0
        target = self._target_units(state, current)
        if target == current:
            return
        side = None if target == 0 else (OrderSide.BUY if target > 0 else OrderSide.SELL)
        if in_position:
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _target_units(self, state: dict[str, bool], current: int) -> int:
        """Net unit target of the source order sequence for this bar (-1, 0 or 1).

        Mirrors the previous port: signal exits first, then the long entry, the short
        entry and the Pine duplicate long entry on ``shortCondition`` (checked against
        the net position before this bar's orders).
        """
        units = current
        if state["long_exit"] and units > 0:
            units = 0
        if state["short_exit"] and units < 0:
            units = 0
        if state["long_entry"] and self.config.allow_long and units <= 0:
            units = 1
        if state["short_entry"]:
            if self.config.allow_short and units >= 0:
                units = -1
            if self.config.allow_long and current <= 0:
                units += 1
        return max(-1, min(1, units))

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_up = self._prev_ssl_up
        prev_down = self._prev_ssl_down

        self._sma_high.update_raw(high)
        self._sma_low.update_raw(low)
        if not self._sma_high.initialized or not self._sma_low.initialized:
            self._prev_high = high
            self._prev_low = low
            return None

        self._hlv, ssl_down, ssl_up = _ssl_levels(
            close=close,
            sma_high=self._sma_high.value,
            sma_low=self._sma_low.value,
            prev_hlv=self._hlv or 0,
        )

        long_entry = long_exit = short_entry = short_exit = False
        if trade and prev_up > 0.0 and prev_down > 0.0:
            long_entry = ssl_up > ssl_down and _crossed_over(prev_high, prev_up, high, ssl_up)
            long_exit = _crossed_under(prev_up, prev_down, ssl_up, ssl_down)
            short_entry = ssl_down > ssl_up and _crossed_under(prev_low, prev_up, low, ssl_up)
            short_exit = _crossed_under(prev_down, prev_up, ssl_down, ssl_up)

        self._prev_high = high
        self._prev_low = low
        self._prev_ssl_up = ssl_up
        self._prev_ssl_down = ssl_down

        if not trade:
            return None
        return {
            "long_entry": long_entry,
            "long_exit": long_exit,
            "short_entry": short_entry,
            "short_exit": short_exit,
        }

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 percent loss exit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl)
        return high >= entry * (100.0 + sl)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._sma_high.reset()
        self._sma_low.reset()
        self._hlv = 0
        self._prev_high = self._prev_low = 0.0
        self._prev_ssl_up = self._prev_ssl_down = 0.0
        self._exit_pending = False
        self._deferred_entry = None
