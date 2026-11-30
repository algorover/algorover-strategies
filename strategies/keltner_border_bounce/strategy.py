from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "keltner-border-bounce"


@dataclass(frozen=True)
class ChannelPoint:
    """Store one completed bar's source price and Keltner levels."""

    price: float
    center: float
    top: float
    bottom: float


@dataclass(frozen=True)
class KeltnerSignals:
    """Return entry and optional center-touch exit signals."""

    enter_long: bool
    enter_short: bool
    close_long: bool
    close_short: bool


def crossover(value: float, level: float, previous_value: float, previous_level: float) -> bool:
    """Match Pine crossover semantics using current and previous values."""
    return value > level and previous_value <= previous_level


def crossunder(value: float, level: float, previous_value: float, previous_level: float) -> bool:
    """Match Pine crossunder semantics using current and previous values."""
    return value < level and previous_value >= previous_level


def keltner_signals(
    *,
    current: ChannelPoint,
    previous: ChannelPoint | None,
    close_on_center_touch: bool,
) -> KeltnerSignals:
    """Calculate the four source signals from two completed channel points."""
    if previous is None:
        return KeltnerSignals(False, False, False, False)
    return KeltnerSignals(
        enter_long=crossover(
            current.price,
            current.bottom,
            previous.price,
            previous.bottom,
        ),
        enter_short=crossunder(
            current.price,
            current.top,
            previous.price,
            previous.top,
        ),
        close_long=close_on_center_touch
        and crossover(
            current.price,
            current.center,
            previous.price,
            previous.center,
        ),
        close_short=close_on_center_touch
        and crossunder(
            current.price,
            current.center,
            previous.price,
            previous.center,
        ),
    )


class KeltnerBorderBounceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for FMZ strategy 433525.

    The legacy fixed one-unit ``trade_size`` is replaced by managed sizing:
    ``initial_capital * leverage * order_fraction`` opening notional.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    keltner_length: PositiveInt = 20
    keltner_deviation: PositiveFloat = 2.0
    close_on_ema_touch: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1881
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.2258


class KeltnerBorderBounce(Strategy):
    """Trade Keltner border crossovers using the source bar-open price.

    Opposite entries close reduce-only first and open only once flat with no
    pending orders. The source has no stop; an added ``stop_loss_pct`` stop
    from the actual average fill latches a reduce-only exit until flat.
    """

    def __init__(self, config: KeltnerBorderBounceConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        # Pine atr uses Wilder smoothing. The source variable named EMA is an SMA.
        self.atr = AverageTrueRange(
            config.keltner_length,
            ma_type=MovingAverageType.WILDER,
        )
        self._open_prices: deque[float] = deque(maxlen=config.keltner_length)
        self._previous_point: ChannelPoint | None = None
        self._exit_pending = False
        self._pending_reversal: OrderSide | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_channel(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._update_channel(bar)
        self._last_close = bar.close.as_double()
        side = self._current_side()
        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(
            bar.high.as_double(), bar.low.as_double(), side,
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = None
        if signals is None:
            return

        if side == 0:
            if self._has_pending_orders():
                return
            if signals.enter_long:
                self._submit_entry(OrderSide.BUY, self._last_close)
            elif signals.enter_short:
                self._submit_entry(OrderSide.SELL, self._last_close)
            return

        if side == 1 and signals.enter_short:
            self._reverse(OrderSide.SELL)
        elif side == -1 and signals.enter_long:
            self._reverse(OrderSide.BUY)
        elif side == 1 and signals.close_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side == -1 and signals.close_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close left the account flat."""
        side = self._pending_reversal
        if side is None or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._submit_entry(side, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, high: float, low: float, side: int) -> bool:
        """Return whether the completed bar traded through the stop from the actual fill."""
        if side == 0:
            return False
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        pct = float(self.config.stop_loss_pct)
        if side == 1:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _update_channel(self, bar: Bar) -> KeltnerSignals | None:
        """Update source indicators and return signals for one completed bar."""
        price = bar.open.as_double()
        self._open_prices.append(price)
        self.atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if len(self._open_prices) < self.config.keltner_length or not self.atr.initialized:
            return None

        center = sum(self._open_prices) / self.config.keltner_length
        width = self.atr.value * float(self.config.keltner_deviation)
        current = ChannelPoint(
            price=price,
            center=center,
            top=center + width,
            bottom=center - width,
        )
        signals = keltner_signals(
            current=current,
            previous=self._previous_point,
            close_on_center_touch=self.config.close_on_ema_touch,
        )
        self._previous_point = current
        return signals

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed market entry (source marketable stop entry)."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=False,
            )
        )

    def _reverse(self, side: OrderSide) -> None:
        """Close the current position reduce-only; open the opposite side once flat."""
        self.cancel_all_orders(self.config.instrument_id)
        self._pending_reversal = side
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _quantity(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            ),
        )

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self._open_prices.clear()
        self._previous_point = None
        self._exit_pending = False
        self._pending_reversal = None
        self._last_close = None
