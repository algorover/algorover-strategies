from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-macd-crossover-double-ma-tracking-strategy"


def crossover(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed above the right series."""
    return previous_left <= previous_right and left > right


def crossunder(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed below the right series."""
    return previous_left >= previous_right and left < right


def fmz_signal(
    *,
    previous_macd: float,
    previous_signal: float,
    macd: float,
    signal: float,
    previous_short_ma: float,
    previous_long_ma: float,
    previous_control_ma: float,
    short_ma: float,
    long_ma: float,
    control_ma: float,
    buy_on_control_cross: bool,
    position: str,
) -> str | None:
    """Return the single position action produced by the PineScript conditions."""
    trend_filter = short_ma > control_ma and short_ma > long_ma
    macd_cross_up = crossover(previous_macd, previous_signal, macd, signal)
    control_cross_up = crossover(
        previous_short_ma,
        previous_control_ma,
        short_ma,
        control_ma,
    )
    buy = trend_filter and macd_cross_up
    if buy_on_control_cross:
        buy = buy or control_cross_up

    macd_cross_down = crossunder(previous_macd, previous_signal, macd, signal)
    sell = trend_filter and macd_cross_down
    stop = crossunder(previous_short_ma, previous_long_ma, short_ma, long_ma) or crossunder(
        previous_short_ma,
        previous_control_ma,
        short_ma,
        control_ma,
    )
    if position == "FLAT" and buy:
        return "ENTER_LONG"
    if position == "LONG" and (sell or stop):
        return "EXIT_LONG"
    return None


class _RollingSma:
    """Maintain a fixed-size simple moving average."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        self.total = 0.0

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return self.total / self.period

    def update_raw(self, value: float) -> None:
        if len(self.values) == self.period:
            self.total -= self.values[0]
        self.values.append(value)
        self.total += value

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _WilderRsi:
    """Calculate PineScript v3 RSI from Wilder moving averages of OHLC4 changes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_source: float | None = None
        self.seed_up: deque[float] = deque(maxlen=period)
        self.seed_down: deque[float] = deque(maxlen=period)
        self.average_up = 0.0
        self.average_down = 0.0
        self.value = 0.0
        self.initialized = False

    def update_raw(self, source: float) -> None:
        if self.previous_source is None:
            self.previous_source = source
            return
        change = source - self.previous_source
        self.previous_source = source
        up = max(change, 0.0)
        down = max(-change, 0.0)
        if not self.initialized:
            self.seed_up.append(up)
            self.seed_down.append(down)
            if len(self.seed_up) < self.period:
                return
            self.average_up = sum(self.seed_up) / self.period
            self.average_down = sum(self.seed_down) / self.period
            self.initialized = True
        else:
            weight = self.period - 1
            self.average_up = (self.average_up * weight + up) / self.period
            self.average_down = (self.average_down * weight + down) / self.period
        if self.average_down == 0.0:
            self.value = 100.0
        elif self.average_up == 0.0:
            self.value = 0.0
        else:
            ratio = self.average_up / self.average_down
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self.previous_source = None
        self.seed_up.clear()
        self.seed_down.clear()
        self.average_up = 0.0
        self.average_down = 0.0
        self.value = 0.0
        self.initialized = False


class RsiMacdCrossoverDoubleMaTrackingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ RSI, MACD, and moving-average strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 72
    signal_length: PositiveInt = 9
    control_length: PositiveInt = 234
    buy_on_control_cross: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 21
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0180156


class RsiMacdCrossoverDoubleMaTrackingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 429962.

    Strategy Refactor V3 (2026-09-26): the source fixed 1 SOL limit entry at the bar close is
    sized by the shared managed capital-fraction decision with the Runtime exposure snapshot
    (a resting entry counts as reserved exposure). The source has no loss exit, so V3 adds
    ``stop_loss_pct`` from the actual average entry price (restart safe); a breach, or a
    position without a strategy record, cancels open orders and latches reduce-only closes
    until actually flat with nothing pending.
    """

    def __init__(self, config: RsiMacdCrossoverDoubleMaTrackingStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be at least 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast length must be less than slow length")
        if config.slow_length >= config.control_length:
            raise ValueError("Slow length must be less than control length")
        self.instrument: Instrument | None = None
        self.rsi = _WilderRsi(config.rsi_length)
        self.fast_rsi_ma = _RollingSma(config.fast_length)
        self.slow_rsi_ma = _RollingSma(config.slow_length)
        self.macd_signal = _RollingSma(config.signal_length)
        self.short_ma = _RollingSma(config.fast_length)
        self.long_ma = _RollingSma(config.slow_length)
        self.control_ma = _RollingSma(config.control_length)
        self.previous_values: tuple[float, float, float, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # The risk exit runs before signals; while it is in progress indicators still advance.
        self._process_bar(bar, trade=not self._risk_exit_active(bar))

    def _risk_exit_active(self, bar: Bar) -> bool:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or exit_hit:
            return self._latch_exit(in_position)
        return False

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        source = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self.rsi.update_raw(source)
        self.short_ma.update_raw(source)
        self.long_ma.update_raw(source)
        self.control_ma.update_raw(source)
        if self.rsi.initialized:
            self.fast_rsi_ma.update_raw(self.rsi.value)
            self.slow_rsi_ma.update_raw(self.rsi.value)
        if self.fast_rsi_ma.initialized and self.slow_rsi_ma.initialized:
            macd = self.fast_rsi_ma.value - self.slow_rsi_ma.value
            self.macd_signal.update_raw(macd)
        if not (
            self.macd_signal.initialized
            and self.short_ma.initialized
            and self.long_ma.initialized
            and self.control_ma.initialized
        ):
            return

        macd = self.fast_rsi_ma.value - self.slow_rsi_ma.value
        current_values = (
            macd,
            self.macd_signal.value,
            self.short_ma.value,
            self.long_ma.value,
            self.control_ma.value,
        )
        previous_values = self.previous_values
        self.previous_values = current_values
        if not trade or previous_values is None or self._has_pending():
            return

        action = fmz_signal(
            previous_macd=previous_values[0],
            previous_signal=previous_values[1],
            macd=current_values[0],
            signal=current_values[1],
            previous_short_ma=previous_values[2],
            previous_long_ma=previous_values[3],
            previous_control_ma=previous_values[4],
            short_ma=current_values[2],
            long_ma=current_values[3],
            control_ma=current_values[4],
            buy_on_control_cross=self.config.buy_on_control_cross,
            position=self._position(),
        )
        if action == "ENTER_LONG":
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif action == "EXIT_LONG":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        return "FLAT"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Loss exit: ``stop_loss_pct`` from the actual average entry price (restart safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _entry_price(self) -> float | None:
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

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            price=self.instrument.make_price(price),
        )
        self.submit_order(order)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.fast_rsi_ma.reset()
        self.slow_rsi_ma.reset()
        self.macd_signal.reset()
        self.short_ma.reset()
        self.long_ma.reset()
        self.control_ma.reset()
        self.previous_values = None
        self._exit_pending = False
