from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "three-week-high-low-momentum"


@dataclass(frozen=True)
class SourceSignals:
    """Return the two Pine signals and their exact comparison inputs."""

    buy: bool
    sell: bool
    latest_high: float
    latest_close: float
    reference_close: float


def source_signals(
    highs: list[float] | tuple[float, ...],
    closes: list[float] | tuple[float, ...],
    lookback_bars: int = 30,
) -> SourceSignals | None:
    """Evaluate ta.highest(high, N), close[1], and close[N] like the source."""
    if lookback_bars < 1:
        raise ValueError("lookback_bars must be positive")
    required = lookback_bars + 1
    if len(highs) < required or len(closes) < required:
        return None
    latest_high = max(highs[-lookback_bars:])
    latest_close = closes[-2]
    reference_close = closes[-required]
    return SourceSignals(
        buy=latest_high >= reference_close,
        sell=latest_close > reference_close,
        latest_high=latest_high,
        latest_close=latest_close,
        reference_close=reference_close,
    )


def source_position_action(signals: SourceSignals, has_long_position: bool) -> str:
    """Return NONE, ENTER_LONG, or CLOSE_LONG for the source statement order."""
    if has_long_position:
        return "CLOSE_LONG" if signals.sell else "NONE"
    # Pine submits entry and close statements in order. Simultaneous signals must
    # not leave a new position after the close statement is evaluated.
    if signals.buy and not signals.sell:
        return "ENTER_LONG"
    return "NONE"


class ThreeWeekHighLowMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 458128 configuration using its representable numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_bars: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0000733596


class ThreeWeekHighLowMomentum(Strategy):
    """Long-only migration of the source 30-bar high and close comparisons.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); one long position, no entry
    while a position or pending order exists. The legacy fixed quantity of 1 maps to
    leverage 10 x order_fraction 0.000061133 (1 x 61.133 median HYPEUSDT daily close,
    2026-05-22..2026-08-20, over 100000 x 10). The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    completed bars; it cancels open orders and closes reduce-only, latched until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, percent loss exit from
    avg_px_open and exit latch.
    """

    def __init__(self, config: ThreeWeekHighLowMomentumConfig) -> None:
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
        window_size = int(config.lookback_bars) + 1
        self._highs: deque[float] = deque(maxlen=window_size)
        self._closes: deque[float] = deque(maxlen=window_size)
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signals = self._advance(bar)
        if not allow_orders:
            return
        trade_id = self.config.instrument_id
        has_long = self.portfolio.is_net_long(trade_id)
        stop_hit = has_long and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(has_long):
                return
            has_long = False
        if signals is None:
            return

        action = source_position_action(signals, has_long)
        if action == "CLOSE_LONG":
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if action != "ENTER_LONG" or self._has_pending():
            return
        self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> SourceSignals | None:
        self._highs.append(bar.high.as_double())
        self._closes.append(bar.close.as_double())
        return source_signals(
            tuple(self._highs),
            tuple(self._closes),
            lookback_bars=int(self.config.lookback_bars),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._closes.clear()
        self._exit_pending = False
