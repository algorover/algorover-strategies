from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


Signal = Literal["LONG", "SHORT"]


def macd_sma_signal(
    previous_histogram: float,
    histogram: float,
    macd: float,
    fast_sma: float,
    slow_sma: float,
    lagged_close: float,
    very_slow_sma: float,
) -> Signal | None:
    """Return the source entry direction when all zero-cross filters agree."""
    if (
        previous_histogram <= 0.0 < histogram
        and macd > 0.0
        and fast_sma > slow_sma
        and lagged_close > very_slow_sma
    ):
        return "LONG"
    if (
        previous_histogram >= 0.0 > histogram
        and macd < 0.0
        and fast_sma < slow_sma
        and lagged_close < very_slow_sma
    ):
        return "SHORT"
    return None


class _Sma:
    """Maintain a fixed-window simple moving average from raw values."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self._total = 0.0
        self.value = 0.0

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update_raw(self, value: float) -> None:
        if len(self._values) == self.period:
            self._total -= self._values[0]
        self._values.append(value)
        self._total += value
        self.value = self._total / len(self._values)

    def reset(self) -> None:
        self._values.clear()
        self._total = 0.0
        self.value = 0.0


class _MacdSma200:
    """Compute the source SMA-based MACD, signal SMA, and very slow SMA."""

    def __init__(
        self,
        fast_period: int,
        slow_period: int,
        signal_period: int,
        very_slow_period: int,
    ) -> None:
        self.fast = _Sma(fast_period)
        self.slow = _Sma(slow_period)
        self.signal = _Sma(signal_period)
        self.very_slow = _Sma(very_slow_period)
        self.macd = 0.0
        self.histogram = 0.0
        self.previous_histogram: float | None = None

    @property
    def initialized(self) -> bool:
        return (
            self.fast.initialized
            and self.slow.initialized
            and self.signal.initialized
            and self.very_slow.initialized
            and self.previous_histogram is not None
        )

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        self.very_slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return

        self.macd = self.fast.value - self.slow.value
        self.signal.update_raw(self.macd)
        if not self.signal.initialized:
            return

        next_histogram = self.macd - self.signal.value
        if self.previous_histogram is None:
            self.previous_histogram = next_histogram
        else:
            self.previous_histogram = self.histogram
        self.histogram = next_histogram

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.very_slow.reset()
        self.macd = 0.0
        self.histogram = 0.0
        self.previous_histogram = None


STRATEGY_SLUG = "macd-sma-200-strategy"


class MacdSma200StrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ strategy 361684."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 12
    slow_period: PositiveInt = 26
    signal_period: PositiveInt = 9
    very_slow_period: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 17
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9.5e-05


class MacdSma200Strategy(Strategy):
    """Trade both directions from the source SMA-MACD zero-cross conditions.

    Strategy Refactor V3: the fixed 1-unit order (and the 1-unit-plus-position
    reversal order) is replaced by the shared managed capital-fraction decision with
    the Runtime exposure snapshot; ``order_fraction`` 0.000075065 reproduces 1 SOL at
    the 2026-05-22..2026-08-20 median daily close 75.065 on 100000 USDT at the original
    venue leverage 10. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A position without a strategy position record (for example after
    a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MacdSma200StrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_period >= config.slow_period:
            raise ValueError("The fast period must be less than the slow period")

        self.instrument: Instrument | None = None
        self.indicator = _MacdSma200(
            int(config.fast_period),
            int(config.slow_period),
            int(config.signal_period),
            int(config.very_slow_period),
        )
        self._closes: deque[float] = deque(maxlen=int(config.slow_period) + 1)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update(bar.close.as_double())
        signal = None
        if self.indicator.initialized and len(self._closes) > int(self.config.slow_period):
            assert self.indicator.previous_histogram is not None
            signal = macd_sma_signal(
                self.indicator.previous_histogram,
                self.indicator.histogram,
                self.indicator.macd,
                self.indicator.fast.value,
                self.indicator.slow.value,
                self._closes[0],
                self.indicator.very_slow.value,
            )
        self._trade(bar, signal == "LONG", signal == "SHORT")

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _update(self, close: float) -> None:
        self._closes.append(close)
        self.indicator.update_raw(close)

    def _has_pending_orders(self) -> bool:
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
            ),
        )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._closes.clear()
        self._exit_pending = False
        self._deferred_entry = None
