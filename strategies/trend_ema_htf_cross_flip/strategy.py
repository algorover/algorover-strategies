from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-ema-htf-cross-flip"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TrendEmaHtfCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_period: PositiveInt = 180
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class TrendEmaHtfCrossFlip(Strategy):
    """5m EMA trend flips with HTF open/close cross filters.

    FMZ index 3629 (Trend-Following-Strategy-with-EMA.md). Long on
    ``crossover(low, ema)`` or HTF close/open cross with EMA below HTF open;
    short on ``crossunder(high, ema)`` with high below EMA or symmetric HTF
    cross. HTF ``request.security(..., \"180\", ...)`` is 180-minute (3h);
    Binance has no 3h → ``1-HOUR-LAST-EXTERNAL``. Chart ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL`` (signal TF not remapped; EMA length stays 180).
    HTF ``tim="180"`` is a timeframe, not a bar-count.

    Changelog 2026-08-17: initial port; HTF 3h remapped to 1h without length rescale.
    Review 2026-08-17: HTF close/open crossover is chart-bar-to-bar (not sticky
    for a whole hour); exits run before the pending gate; same-bar net follows
    Pine's sequential independent ``if`` order (entry then close_all).
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill with a latch.
    """

    def __init__(self, config: TrendEmaHtfCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_ema: float | None = None
        self._htf_open: float | None = None
        self._htf_close: float | None = None
        self._seen_htf_open: float | None = None
        self._seen_htf_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)
            elif data.bar_type == self.htf_bar_type:
                self._advance_htf(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance_signal(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return

        low_long, high_short, htf_bull, htf_bear, ema, htf_open = signals
        close = bar.close.as_double()
        want = 1 if is_long else (-1 if is_short else 0)
        if low_long:
            want = 1
        if htf_bull and ema < htf_open and want == 0:
            want = 1
        if htf_bear and want > 0:
            want = 0
        if high_short:
            want = -1
        if htf_bear and ema > htf_open and want == 0:
            want = -1
        if htf_bull and want < 0:
            want = 0

        start = 1 if is_long else (-1 if is_short else 0)
        if want == start:
            return
        side = OrderSide.BUY if want == 1 else (OrderSide.SELL if want == -1 else None)
        if start != 0:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if want == 1:
            self._enter(OrderSide.BUY, close)
        elif want == -1:
            self._enter(OrderSide.SELL, close)

    def _advance_htf(self, bar: Bar) -> None:
        self._htf_open = bar.open.as_double()
        self._htf_close = bar.close.as_double()

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, float, float] | None:
        return self._advance_signal(bar, trade=trade)

    def _advance_signal(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, float, float] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._ema = ema_next(self._ema, close, int(self.config.ema_period))
        htf_open = self._htf_open
        htf_close = self._htf_close
        if self._ema is None or htf_open is None or htf_close is None:
            self._stash_bar(low, high)
            return None

        ema = self._ema
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_ema = self._prev_ema
        prev_htf_open = self._seen_htf_open
        prev_htf_close = self._seen_htf_close

        low_long = False
        high_short = False
        if prev_low is not None and prev_ema is not None:
            low_long = crossed_over(prev_low, prev_ema, low, ema)
        if prev_high is not None and prev_ema is not None:
            high_short = crossed_under(prev_high, prev_ema, high, ema) and high < ema

        htf_bull = False
        htf_bear = False
        if prev_htf_open is not None and prev_htf_close is not None:
            htf_bull = crossed_over(prev_htf_close, prev_htf_open, htf_close, htf_open)
            htf_bear = crossed_under(prev_htf_close, prev_htf_open, htf_close, htf_open)

        self._stash_bar(low, high)
        self._seen_htf_open = htf_open
        self._seen_htf_close = htf_close
        if not trade:
            return None
        return low_long, high_short, htf_bull, htf_bear, ema, htf_open

    def _stash_bar(self, low: float, high: float) -> None:
        self._prev_low = low
        self._prev_high = high
        self._prev_ema = self._ema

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema = None
        self._prev_low = None
        self._prev_high = None
        self._prev_ema = None
        self._htf_open = None
        self._htf_close = None
        self._seen_htf_open = None
        self._seen_htf_close = None
