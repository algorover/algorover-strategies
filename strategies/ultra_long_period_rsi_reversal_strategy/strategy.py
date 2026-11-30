from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "ultra-long-period-rsi-reversal-strategy"


PriceSource = Literal["close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"]
SignalSide = Literal[-1, 0, 1]


class WilderRsi:
    """Calculate Pine v3 RSI using Wilder running averages."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._up_seed: list[float] = []
        self._down_seed: list[float] = []
        self._average_up: float | None = None
        self._average_down: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return
        change = value - self._previous
        self._previous = value
        up = max(change, 0.0)
        down = max(-change, 0.0)
        if self._average_up is None or self._average_down is None:
            self._up_seed.append(up)
            self._down_seed.append(down)
            if len(self._up_seed) < self.period:
                return
            self._average_up = sum(self._up_seed) / self.period
            self._average_down = sum(self._down_seed) / self.period
        else:
            self._average_up = ((self.period - 1) * self._average_up + up) / self.period
            self._average_down = ((self.period - 1) * self._average_down + down) / self.period
        if self._average_down == 0.0:
            self.value = 100.0
        elif self._average_up == 0.0:
            self.value = 0.0
        else:
            ratio = self._average_up / self._average_down
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._up_seed.clear()
        self._down_seed.clear()
        self._average_up = None
        self._average_down = None


def source_signal(
    *,
    previous_rsi: float | None,
    current_rsi: float,
    oversold: float,
    overbought: float,
) -> SignalSide:
    """Return the Pine entry side for threshold crossings on the current bar."""
    if previous_rsi is None:
        return 0
    if current_rsi > oversold and previous_rsi <= oversold:
        return 1
    if current_rsi < overbought and previous_rsi >= overbought:
        return -1
    return 0


def bar_source_value(bar: Bar, source: PriceSource) -> float:
    """Return one Pine-compatible OHLC source value from a completed bar."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    if source == "open":
        return open_price
    if source == "high":
        return high
    if source == "low":
        return low
    if source == "hl2":
        return (high + low) / 2.0
    if source == "hlc3":
        return (high + low + close) / 3.0
    if source == "hlcc4":
        return (high + low + close + close) / 4.0
    if source == "ohlc4":
        return (open_price + high + low + close) / 4.0
    return close


class UltraLongPeriodRsiReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 426391."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 65
    oversold: float = 40.0
    overbought: float = 60.0
    price_source: PriceSource = "close"
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 7.5065e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 9e-05


class UltraLongPeriodRsiReversalStrategy(Strategy):
    """Reverse a net position when the one-minute RSI crosses either threshold.

    V3: reversals close reduce-only first and open once flat; an added percent stop
    from the actual average fill latches reduce-only closes.
    """

    def __init__(self, config: UltraLongPeriodRsiReversalStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = WilderRsi(config.rsi_period)
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._route(bar, self._advance(bar))

    def _advance(self, bar: Bar) -> int:
        """Return the source entry side (+1/-1) on a threshold cross once trading is allowed, else 0."""
        return self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> int:
        self.rsi.update(bar_source_value(bar, self.config.price_source))
        if not self.rsi.initialized:
            return 0
        assert self.rsi.value is not None
        target = source_signal(
            previous_rsi=self._previous_rsi,
            current_rsi=self.rsi.value,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
        )
        self._previous_rsi = self.rsi.value
        return target if allow_orders else 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _route(self, bar: Bar, direction: int) -> None:
        """V3 routing: exit latch, percent stop, then close-first reversals."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return
        if direction == 0 or self._has_pending():
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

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

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.rsi.reset()
        self._previous_rsi = None
