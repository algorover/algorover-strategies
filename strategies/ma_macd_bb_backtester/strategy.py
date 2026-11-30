from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-macd-bb-backtester"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def bollinger_values(values: tuple[float, ...], multiplier: float) -> tuple[float, float, float]:
    """Return the population-based middle, upper, and lower Bollinger values."""
    middle = sum(values) / len(values)
    variance = sum((value - middle) ** 2 for value in values) / len(values)
    deviation = multiplier * sqrt(variance)
    return middle, middle + deviation, middle - deviation


def selected_action(
    *,
    indicator: str,
    direction: str,
    position: str,
    previous_close: float,
    close: float,
    previous_primary: float,
    primary: float,
    middle: float | None = None,
    upper: float | None = None,
    lower: float | None = None,
) -> str | None:
    """Return one entry or exit action from the selected PineScript signal rules."""
    if indicator == "BB":
        assert middle is not None and upper is not None and lower is not None
        long_entry = close < lower
        short_entry = close > upper
        long_exit = close > middle
        short_exit = close < middle
    else:
        long_entry = crossover(previous_close, previous_primary, close, primary)
        short_entry = crossunder(previous_close, previous_primary, close, primary)
        long_exit = short_entry
        short_exit = long_entry

    if position == "LONG":
        return "EXIT_LONG" if long_exit else None
    if position == "SHORT":
        return "EXIT_SHORT" if short_exit else None
    if direction == "Long" and long_entry:
        return "ENTER_LONG"
    if direction == "Short" and short_entry:
        return "ENTER_SHORT"
    return None


class _Macd:
    """Reproduce PineScript MACD with fast, slow, and signal EMAs."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return self.signal.value

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class MaMacdBbBacktesterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the selectable MA, MACD, or Bollinger strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    indicator: str = "MA"
    direction: str = "Long"
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_smoothing: PositiveInt = 9
    ma_length: PositiveInt = 50
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 110
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MaMacdBbBacktester(Strategy):
    """Bar-based migration of the FMZ MA MACD BB backtesting strategy.

    Strategy Refactor V3: the single entry goes only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the source
    ``position_size_pct`` share of account equity floored to whole units). The source
    has no stop; the added ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (so it also covers a restart); a net position
    without a strategy position record is closed. Risk exits latch until flat with
    nothing pending.
    """

    def __init__(self, config: MaMacdBbBacktesterConfig) -> None:
        super().__init__(config)
        if config.indicator not in {"MA", "MACD", "BB"}:
            raise ValueError("Indicator must be MA, MACD, or BB")
        if config.direction not in {"Long", "Short"}:
            raise ValueError("Direction must be Long or Short")
        if config.fast_length >= config.slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )

        history_length = max(config.ma_length, config.bb_length)
        self.closes: deque[float] = deque(maxlen=history_length)
        self.macd = _Macd(config.fast_length, config.slow_length, config.signal_smoothing)
        self.previous_left: float | None = None
        self.previous_primary: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        inputs = self._process_bar(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if inputs is None or self._has_pending():
            return

        position = "LONG" if is_long else "SHORT" if is_short else "FLAT"
        action = selected_action(
            indicator=self.config.indicator,
            direction=self.config.direction,
            position=position,
            **inputs,
        )
        close = bar.close.as_double()
        if action in {"EXIT_LONG", "EXIT_SHORT"}:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "ENTER_LONG":
            self._enter(OrderSide.BUY, close)
        elif action == "ENTER_SHORT":
            self._enter(OrderSide.SELL, close)

    def _process_bar(self, bar: Bar, *, trade: bool) -> dict | None:
        """Advance indicators; return the crossing inputs on a tradeable bar."""
        close = bar.close.as_double()
        self.closes.append(close)
        self.macd.update_raw(close)

        left, primary, bands = self._current_values(close)
        if primary is None:
            return None

        previous_left = self.previous_left
        previous_primary = self.previous_primary
        self.previous_left = left
        self.previous_primary = primary
        if not trade or previous_left is None or previous_primary is None:
            return None
        return {
            "previous_close": previous_left,
            "close": left,
            "previous_primary": previous_primary,
            "primary": primary,
            "middle": bands[0] if bands else None,
            "upper": bands[1] if bands else None,
            "lower": bands[2] if bands else None,
        }

    def _current_values(
        self,
        close: float,
    ) -> tuple[float, float | None, tuple[float, float, float] | None]:
        """Return the crossing pair and optional Bollinger triplet."""
        if self.config.indicator == "MACD":
            if not self.macd.initialized:
                return self.macd.line, None, None
            return self.macd.line, self.macd.signal_line, None
        if self.config.indicator == "MA":
            if len(self.closes) < self.config.ma_length:
                return close, None, None
            values = tuple(self.closes)[-self.config.ma_length :]
            return close, sum(values) / len(values), None
        if len(self.closes) < self.config.bb_length:
            return close, None, None
        values = tuple(self.closes)[-self.config.bb_length :]
        bands = bollinger_values(values, self.config.bb_mult)
        return close, bands[0], bands

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.closes.clear()
        self.macd.reset()
        self.previous_left = None
        self.previous_primary = None
        self._exit_pending = False
