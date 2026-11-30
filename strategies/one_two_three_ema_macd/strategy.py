from __future__ import annotations

from collections import deque
from datetime import timedelta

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


STRATEGY_SLUG = "one-two-three-ema-macd"


def pattern_direction(
    opens: tuple[float, float, float, float],
    closes: tuple[float, float, float, float],
    *,
    short_ema: float,
    long_ema: float,
    macd_line: float,
    signal_line: float,
) -> str | None:
    """Return the direction from the original four-candle, EMA, and MACD rules."""
    candle_1_open, candle_2_open, _, current_open = opens
    candle_1_close, candle_2_close, candle_3_close, current_close = closes

    buy_pattern = (
        candle_1_close > candle_1_open
        and candle_2_close < candle_2_open
        and candle_3_close > candle_1_close
        and current_close > candle_1_close
    )
    if (
        buy_pattern
        and current_close > short_ema
        and current_close > long_ema
        and macd_line > signal_line
    ):
        return "LONG"

    sell_pattern = (
        candle_1_close < candle_1_open
        and candle_2_close > candle_2_open
        and candle_3_close < candle_1_close
        and current_close < candle_1_close
    )
    if (
        sell_pattern
        and current_close < short_ema
        and current_close < long_ema
        and macd_line < signal_line
    ):
        return "SHORT"
    return None


class _Macd:
    """Reproduce the PineScript ta.macd line and signal line with three EMAs."""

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


class OneTwoThreeEmaMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the 1-2-3 candle, dual EMA, and MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    short_ema_period: PositiveInt = 9
    long_ema_period: PositiveInt = 20
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.319623
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.384


class OneTwoThreeEmaMacd(Strategy):
    """Faithful migration of the four-candle pattern strategy from FMZ 444003.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    5 BTC ``quantity``). The source exits only on an opposite-colour candle, so
    ``stop_loss_pct`` closes when a completed bar breaches that distance from the actual
    average entry (also after a restart); a net position without a strategy position
    record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: OneTwoThreeEmaMacdConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_ema_period >= config.long_ema_period:
            raise ValueError("The short EMA period must be less than the long EMA period")
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("The MACD fast period must be less than the slow period")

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

        self.short_ema = ExponentialMovingAverage(config.short_ema_period)
        self.long_ema = ExponentialMovingAverage(config.long_ema_period)
        self.macd = _Macd(
            config.macd_fast_period,
            config.macd_slow_period,
            config.macd_signal_period,
        )
        self.bars: deque[Bar] = deque(maxlen=4)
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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        self._update_state(bar)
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
        if not self._ready() or self._has_pending_orders():
            return

        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        if is_long:
            if current_close < current_open:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_short:
            if current_close > current_open:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        opens = tuple(item.open.as_double() for item in self.bars)
        closes = tuple(item.close.as_double() for item in self.bars)
        direction = pattern_direction(
            opens,  # type: ignore[arg-type]
            closes,  # type: ignore[arg-type]
            short_ema=self.short_ema.value,
            long_ema=self.long_ema.value,
            macd_line=self.macd.line,
            signal_line=self.macd.signal_line,
        )
        if direction == "LONG":
            self._enter(OrderSide.BUY, current_close)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, current_close)

    def _update_state(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.bars.append(bar)
        self.short_ema.update_raw(close)
        self.long_ema.update_raw(close)
        self.macd.update_raw(close)

    def _ready(self) -> bool:
        return (
            len(self.bars) == 4
            and self.short_ema.initialized
            and self.long_ema.initialized
            and self.macd.initialized
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.short_ema.reset()
        self.long_ema.reset()
        self.macd.reset()
        self.bars.clear()
        self._exit_pending = False
