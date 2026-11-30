from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kase-dynamic-stop-loss"


def weighted_mean(values: tuple[float, ...]) -> float:
    """Return a Pine-compatible linearly weighted mean for oldest-first values."""
    denominator = sum(range(1, len(values) + 1))
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


def population_std(values: tuple[float, ...]) -> float:
    """Return the population standard deviation used by Pine v4 stdev."""
    mean = sum(values) / len(values)
    return sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def position_signal(*, close: float, res_price: float, reverse: bool) -> int:
    """Return 1 for long or -1 for short, optionally reversing the source signal."""
    signal = -1 if close < res_price else 1
    return -signal if reverse else signal


class KaseSignalState:
    """Incrementally reproduce the Pine Kase Dev Stops series on closed bars."""

    def __init__(self, length: int, level: int, reverse: bool) -> None:
        if not 2 <= length <= 100:
            raise ValueError("length must be between 2 and 100")
        if level not in (1, 2, 3, 4):
            raise ValueError("level must be between 1 and 4")
        self.length = length
        self.level = level
        self.reverse = reverse
        self.highs: deque[float] = deque(maxlen=length + 1)
        self.lows: deque[float] = deque(maxlen=length + 1)
        self.range_widths: deque[float] = deque(maxlen=20)
        self.pk_inputs: deque[float] = deque(maxlen=3)
        self.upper_candidates: deque[float] = deque(maxlen=20)
        self.lower_candidates: deque[float] = deque(maxlen=20)

    def update(self, *, high: float, low: float, close: float, atr: float | None) -> int | None:
        """Consume one closed bar and return the desired side once every series is ready."""
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) >= 2:
            self.range_widths.append(max(tuple(self.highs)[-2:]) - min(tuple(self.lows)[-2:]))

        pk: float | None = None
        if len(self.highs) == self.length + 1 and atr is not None and atr > 0.0:
            scale = atr * sqrt(self.length)
            rwh = (high - self.lows[0]) / scale
            rwl = (self.highs[0] - low) / scale
            self.pk_inputs.append(rwh - rwl)
            if len(self.pk_inputs) == 3:
                pk = weighted_mean(tuple(self.pk_inputs))

        if len(self.range_widths) == 20:
            widths = tuple(self.range_widths)
            avtr = sum(widths) / 20.0
            deviation = population_std(widths)
            multiplier = float(self.level - 1)
            self.upper_candidates.append(high - avtr - multiplier * deviation)
            self.lower_candidates.append(low + avtr + multiplier * deviation)

        if pk is None or len(self.upper_candidates) < 20:
            return None
        res_price = (
            max(self.upper_candidates)
            if pk > 0.0
            else min(self.lower_candidates)
        )
        return position_signal(close=close, res_price=res_price, reverse=self.reverse)

    def reset(self) -> None:
        """Clear all rolling series."""
        self.highs.clear()
        self.lows.clear()
        self.range_widths.clear()
        self.pk_inputs.clear()
        self.upper_candidates.clear()
        self.lower_candidates.clear()


class KaseDynamicStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the daily Kase Dev Stops reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 30
    level: PositiveInt = 4
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class KaseDynamicStopLoss(Strategy):
    """Hold the side selected by the Kase Dev Stops price boundary.

    The source does not submit separate protective orders. Its dynamic stop
    boundary selects long or short on every closed daily bar, and an opposing
    selection reverses the open position.

    The source's fixed one-unit entry is mapped to managed ``order_fraction``
    (1 ETH at the benchmark-window median daily close, 1860.175 USDT, over
    100000 USDT at leverage 1).

    Managed runtime: opening orders go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposing selection closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KaseDynamicStopLossConfig) -> None:
        super().__init__(config)
        if not 2 <= int(config.length) <= 100:
            raise ValueError("length must be between 2 and 100")
        if int(config.level) not in (1, 2, 3, 4):
            raise ValueError("level must be between 1 and 4")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(
            int(config.length),
            ma_type=MovingAverageType.WILDER,
        )
        self.signal_state = KaseSignalState(
            length=int(config.length),
            level=int(config.level),
            reverse=config.reverse,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _update_signal(self, bar: Bar) -> int | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        atr = self.atr.value if self.atr.initialized else None
        return self.signal_state.update(high=high, low=low, close=close, atr=atr)

    def _has_pending(self) -> bool:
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
            )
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
        self.atr.reset()
        self.signal_state.reset()
