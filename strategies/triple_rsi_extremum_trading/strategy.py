from __future__ import annotations

from datetime import datetime, timedelta, timezone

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


STRATEGY_SLUG = "triple-rsi-extremum-trading"


class TripleRsiExtremumTradingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 2
    middle_period: PositiveInt = 7
    slow_period: PositiveInt = 14
    accuracy: PositiveInt = 3
    long_enabled: bool = True
    short_enabled: bool = True
    from_year: PositiveInt = 1900
    to_year: PositiveInt = 2100
    from_month: PositiveInt = 1
    to_month: PositiveInt = 12
    from_day: PositiveInt = 1
    to_day: PositiveInt = 31
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _WilderRma:
    """Incrementally reproduce Pine v3 ``rma`` initialization and updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + sample) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _PineRsi:
    """Compute RSI from paired Wilder averages with Pine edge-case values."""

    def __init__(self, period: int) -> None:
        self._up = _WilderRma(period)
        self._down = _WilderRma(period)

    def update(self, change: float) -> float | None:
        up = self._up.update(max(change, 0.0))
        down = self._down.update(max(-change, 0.0))
        if up is None or down is None:
            return None
        if down == 0.0:
            return 100.0
        if up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + up / down)

    def reset(self) -> None:
        self._up.reset()
        self._down.reset()


def _triple_rsi_signal(
    fast_rsi: float,
    middle_rsi: float,
    slow_rsi: float,
    accuracy: int,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` using the original thresholds."""
    adjustment = 10 - accuracy
    long_signal = (
        fast_rsi < 5 + adjustment
        and middle_rsi < 10 + adjustment * 2
        and slow_rsi < 15 + adjustment * 3
    )
    short_signal = (
        fast_rsi > 95 - adjustment
        and middle_rsi > 90 - adjustment * 2
        and slow_rsi > 85 - adjustment * 3
    )
    return long_signal, short_signal


class TripleRsiExtremumTrading(Strategy):
    """Bar-close port of FMZ 430844 using three Pine-compatible RSI values.

    The source's duplicated exit expression only closes long positions when a
    bar closes above its open. This implementation intentionally preserves that
    asymmetry instead of applying the prose description to short positions.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    The legacy ``notional_fraction`` 1.0 maps to leverage 1 x order_fraction 1.0 with
    envelope 1.0, so new entries are rejected while current equity is below the
    initial capital.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: TripleRsiExtremumTradingConfig) -> None:
        super().__init__(config)
        if not 1 <= int(config.accuracy) <= 10:
            raise ValueError("accuracy must be between 1 and 10")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._validate_date_parts(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_rsi = _PineRsi(int(config.fast_period))
        self._middle_rsi = _PineRsi(int(config.middle_period))
        self._slow_rsi = _PineRsi(int(config.slow_period))
        self._previous_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    @staticmethod
    def _validate_date_parts(config: TripleRsiExtremumTradingConfig) -> None:
        try:
            datetime(int(config.from_year), int(config.from_month), int(config.from_day))
            datetime(int(config.to_year), int(config.to_month), int(config.to_day))
        except ValueError as exc:
            raise ValueError("trading window contains an invalid date") from exc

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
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

        long_signal, short_signal = signals
        close = bar.close.as_double()

        # Pine evaluates this duplicated long-only exit on every completed bar.
        if is_long and close > bar.open.as_double():
            self.close_all_positions(trade_id, reduce_only=True)
            return
        entry = None
        if long_signal and self.config.long_enabled and not is_long:
            entry = (OrderSide.BUY, close)
        elif short_signal and self.config.short_enabled and not is_short:
            entry = (OrderSide.SELL, close)
        after_window = self._after_window(bar.ts_event)
        if entry is not None:
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = None if after_window else entry
                self.close_all_positions(trade_id, reduce_only=True)
                return
            if not after_window:
                self._open(*entry)
        if after_window and in_position:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        fast = self._fast_rsi.update(change)
        middle = self._middle_rsi.update(change)
        slow = self._slow_rsi.update(change)
        if fast is None or middle is None or slow is None or not trade:
            return None
        if not self._in_window(bar.ts_event):
            return False, False
        return _triple_rsi_signal(fast, middle, slow, int(self.config.accuracy))

    def _window_bounds(self) -> tuple[datetime, datetime]:
        start = datetime(
            int(self.config.from_year),
            int(self.config.from_month),
            int(self.config.from_day),
            tzinfo=timezone.utc,
        )
        end = datetime(
            int(self.config.to_year),
            int(self.config.to_month),
            int(self.config.to_day),
            23,
            59,
            tzinfo=timezone.utc,
        )
        return start, end

    def _bar_time(self, ts_event: int) -> datetime:
        return datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc)

    def _in_window(self, ts_event: int) -> bool:
        start, end = self._window_bounds()
        current = self._bar_time(ts_event)
        return start < current < end

    def _after_window(self, ts_event: int) -> bool:
        _, end = self._window_bounds()
        return self._bar_time(ts_event) > end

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
        self._previous_close = None
        self._fast_rsi.reset()
        self._middle_rsi.reset()
        self._slow_rsi.reset()
        self._exit_pending = False
        self._deferred_entry = None
