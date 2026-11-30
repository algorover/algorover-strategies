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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-cci-fusion"


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def _mean(values: deque[float]) -> float:
    return sum(values) / len(values)


def _population_std(values: deque[float]) -> float:
    average = _mean(values)
    return (sum((value - average) ** 2 for value in values) / len(values)) ** 0.5


class RsiCciFusion:
    """Calculate the nested Pine RSI-CCI fusion series and its dynamic bands."""

    def __init__(self, length: int, rsi_weight: float) -> None:
        if length <= 0:
            raise ValueError("length must be positive")
        if not 0.0 <= rsi_weight <= 1.0:
            raise ValueError("rsi_weight must be between zero and one")
        self.length = length
        self.rsi_weight = rsi_weight
        self.rsi = RelativeStrengthIndex(length, ma_type=MovingAverageType.WILDER)
        self._typical_prices: deque[float] = deque(maxlen=length)
        self._rsi_values: deque[float] = deque(maxlen=length)
        self._cci_values: deque[float] = deque(maxlen=length)
        self._combined_values: deque[float] = deque(maxlen=length)
        self._rescaled_values: deque[float] = deque(maxlen=length)
        self.rescaled: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None

    @property
    def initialized(self) -> bool:
        return self.lower_band is not None and self.upper_band is not None

    def update(self, high: float, low: float, close: float) -> None:
        typical_price = (high + low + close) / 3.0
        self._typical_prices.append(typical_price)
        self.rsi.update_raw(close)

        cci: float | None = None
        if len(self._typical_prices) == self.length:
            typical_mean = _mean(self._typical_prices)
            mean_deviation = sum(
                abs(value - typical_mean) for value in self._typical_prices
            ) / self.length
            if mean_deviation != 0.0:
                cci = (typical_price - typical_mean) / (0.015 * mean_deviation)

        if not self.rsi.initialized or cci is None:
            return
        self._rsi_values.append(self.rsi.value * 100.0)
        self._cci_values.append(cci)
        if len(self._rsi_values) != self.length or len(self._cci_values) != self.length:
            return

        rsi_std = _population_std(self._rsi_values)
        cci_std = _population_std(self._cci_values)
        if rsi_std == 0.0 or cci_std == 0.0:
            return
        rsi_z = (self._rsi_values[-1] - _mean(self._rsi_values)) / rsi_std
        cci_z = (self._cci_values[-1] - _mean(self._cci_values)) / cci_std
        combined = self.rsi_weight * rsi_z + (1.0 - self.rsi_weight) * cci_z
        self._combined_values.append(combined)
        if len(self._combined_values) != self.length:
            return

        combined_std = _population_std(self._combined_values)
        rescaled = combined * combined_std + _mean(self._combined_values)
        self._rescaled_values.append(rescaled)
        self.rescaled = rescaled
        if len(self._rescaled_values) != self.length:
            return

        rescaled_mean = _mean(self._rescaled_values)
        rescaled_std = _population_std(self._rescaled_values)
        self.upper_band = rescaled_mean + rescaled_std
        self.lower_band = rescaled_mean - rescaled_std

    def reset(self) -> None:
        self.rsi.reset()
        self._typical_prices.clear()
        self._rsi_values.clear()
        self._cci_values.clear()
        self._combined_values.clear()
        self._rescaled_values.clear()
        self.rescaled = None
        self.upper_band = None
        self.lower_band = None


def fusion_cross_signals(
    *,
    previous_rescaled: float,
    previous_upper: float,
    previous_lower: float,
    rescaled: float,
    upper: float,
    lower: float,
) -> tuple[bool, bool]:
    """Return the Pine buy and sell crossover signals, in that order."""
    buy_signal = previous_rescaled <= previous_lower and rescaled > lower
    sell_signal = previous_rescaled >= previous_upper and rescaled < upper
    return buy_signal, sell_signal


class RsiCciFusionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 427272."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    rsi_weight: float = 0.5
    enable_short: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 12
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 6.1133e-05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.4e-05


class RsiCciFusionStrategy(Strategy):
    """Trade bar-close crossings of the source RSI-CCI fusion bands.

    Changelog 2026-09-26: Strategy Refactor V3. The former fixed 1-unit quantity is a
    managed ``order_fraction`` of ``initial_capital x leverage`` sized through the shared
    capital-fraction decision with the Runtime exposure snapshot. With ``enable_short``
    an opposite signal first closes the open position reduce-only and opens the new
    side only from ``on_position_closed`` once flat with nothing pending. Added
    ``stop_loss_pct`` loss exit from the actual average fill on completed bars; it (or a
    position without an average entry, e.g. after a restart) cancels open orders and
    latches reduce-only closes until flat, with no entry on that path.
    """

    def __init__(self, config: RsiCciFusionConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.rsi_weight <= 1.0:
            raise ValueError("rsi_weight must be between zero and one")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.fusion = RsiCciFusion(config.length, config.rsi_weight)
        self._previous_rescaled: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[int, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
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
        self.fusion.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if allow_orders:
            # A deferred flip entry belongs to the bar that produced it only.
            self._deferred_entry = None
            side = self._current_side()
            if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
                if self._latch_exit(side != 0):
                    allow_orders = False
        rescaled = self.fusion.rescaled
        upper = self.fusion.upper_band
        lower = self.fusion.lower_band
        if rescaled is None or upper is None or lower is None:
            return

        if (
            allow_orders
            and self._previous_rescaled is not None
            and self._previous_upper is not None
            and self._previous_lower is not None
        ):
            buy_signal, sell_signal = fusion_cross_signals(
                previous_rescaled=self._previous_rescaled,
                previous_upper=self._previous_upper,
                previous_lower=self._previous_lower,
                rescaled=rescaled,
                upper=upper,
                lower=lower,
            )
            close = bar.close.as_double()
            if buy_signal:
                self._submit_target(1, close)
            if sell_signal:
                if self.config.enable_short:
                    self._submit_target(-1, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)

        self._previous_rescaled = rescaled
        self._previous_upper = upper
        self._previous_lower = lower

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target(self, target: int, price: float) -> None:
        """Move to a net target while preserving Pine's no-pyramiding behavior.

        An opposite position is closed reduce-only first; the new side opens only from
        ``on_position_closed`` once actually flat with no pending orders.
        """
        current_side = self._current_side()
        if target == current_side:
            return
        if current_side != 0:
            self._deferred_entry = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._deferred_entry is not None or self._has_pending():
            return
        self._enter(target, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        target, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._current_side() != 0 or self._has_pending():
            return
        self._enter(target, price)

    def _enter(self, target: int, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fusion.reset()
        self._previous_rescaled = None
        self._previous_upper = None
        self._previous_lower = None
        self._exit_pending = False
        self._deferred_entry = None
