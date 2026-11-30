from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dynamic-trend-following-multi-indicator-staged-take-profit"


class _PineEma:
    """Incrementally reproduce Pine EMA seeding and updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRma:
    """Incrementally reproduce Pine RMA seeding and updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.length:
                self.value = sum(self._seed) / self.length
            return self.value
        self.value = ((self.length - 1.0) * self.value + value) / self.length
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _PineRsi:
    """Incrementally reproduce Pine RSI with Wilder smoothing."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gain = _PineRma(length)
        self.loss = _PineRma(length)

    def update(self, close: float) -> float | None:
        if self.previous is None:
            self.previous = close
            return None
        change = close - self.previous
        self.previous = close
        average_gain = self.gain.update(max(change, 0.0))
        average_loss = self.loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def reset(self) -> None:
        self.previous = None
        self.gain.reset()
        self.loss.reset()


def fmz_signal(
    fast_ema: float,
    slow_ema: float,
    rsi: float,
    macd: float,
    signal: float,
    previous_macd: float,
    previous_signal: float,
) -> str | None:
    """Return the source entry direction for one completed bar."""
    crossed_up = macd > signal and previous_macd < previous_signal
    crossed_down = macd < signal and previous_macd > previous_signal
    if fast_ema > slow_ema and crossed_up and rsi < 70.0:
        return "LONG"
    if fast_ema < slow_ema and crossed_down and rsi > 30.0:
        return "SHORT"
    return None


def risk_size_multiplier(atr: float, order_fraction: float) -> float:
    """Return the bounded source ATR-risk multiplier on the managed order budget.

    The source sized ``equity * 0.05 * leverage / atr`` of notional, capped at 40 percent
    of equity. With ``leverage * order_fraction`` as the cap, the risk term becomes the
    dimensionless multiplier ``0.05 / (atr * order_fraction)`` clamped to ``(0, 1]``.
    """
    if atr <= 0.0 or order_fraction <= 0.0:
        return 1.0
    return min(1.0, 0.05 / (atr * order_fraction))


def initial_risk_levels(
    entry_price: float,
    side: str,
    stop_loss_pct: float,
    first_take_profit_pct: float,
    second_take_profit_pct: float,
) -> tuple[float, float, float]:
    """Return stop, first target, and initial second target prices."""
    stop_fraction = stop_loss_pct / 100.0
    first_fraction = first_take_profit_pct / 100.0
    second_fraction = second_take_profit_pct / 100.0
    if side == "LONG":
        return (
            entry_price * (1.0 - stop_fraction),
            entry_price * (1.0 + first_fraction),
            entry_price * (1.0 + second_fraction),
        )
    return (
        entry_price * (1.0 + stop_fraction),
        entry_price * (1.0 - first_fraction),
        entry_price * (1.0 - second_fraction),
    )


def adjusted_second_target(bar_extreme: float, side: str) -> float:
    """Return the source second target reset four percent beyond the trigger bar."""
    return bar_extreme * (1.04 if side == "LONG" else 0.96)


class DynamicTrendFollowingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the migrated FMZ multi-indicator strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 15
    rsi_length: PositiveInt = 7
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    first_take_profit_pct: PositiveFloat = 8.0
    second_take_profit_pct: PositiveFloat = 12.0
    first_take_profit_qty_pct: PositiveFloat = 50.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 3.0
    order_fraction: PositiveFloat = 0.13333333
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.16


class DynamicTrendFollowingStrategy(Strategy):
    """Bar-based migration of FMZ strategy 481356.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; the source ATR-risk formula survives as a bounded
    ``strategy_size_multiplier`` on ``leverage * order_fraction`` (the former 40 percent
    cap). The first take-profit is a reduce-only partial close sized from the current
    actual position. Stop, second target and EMA-reversal exits latch (cancel open
    orders, keep closing reduce-only) until flat with nothing pending; levels come from
    the actual average entry price.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing (leverage_multiple replaced by
    leverage), partial close from the actual position and exit latch.
    """

    def __init__(self, config: DynamicTrendFollowingStrategyConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("Fast EMA length must be less than slow EMA length")
        if not 0.0 < config.first_take_profit_qty_pct <= 100.0:
            raise ValueError("First take-profit quantity percent must be in (0, 100]")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.fast_ema = _PineEma(config.fast_length)
        self.slow_ema = _PineEma(config.slow_length)
        self.macd_fast = _PineEma(12)
        self.macd_slow = _PineEma(26)
        self.macd_signal = _PineEma(9)
        self.rsi = _PineRsi(config.rsi_length)
        self.atr = _PineRma(config.atr_period)
        self.previous_close: float | None = None
        self.previous_macd: float | None = None
        self.previous_macd_signal: float | None = None
        self.partial_take_profit_triggered = False
        self.second_take_profit_price: float | None = None
        self._exit_pending = False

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
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_close = self.previous_close
        true_range = high - low
        if prior_close is not None:
            true_range = max(true_range, abs(high - prior_close), abs(low - prior_close))

        fast = self.fast_ema.update(close)
        slow = self.slow_ema.update(close)
        rsi = self.rsi.update(close)
        atr = self.atr.update(true_range)
        macd_fast = self.macd_fast.update(close)
        macd_slow = self.macd_slow.update(close)
        macd = None if macd_fast is None or macd_slow is None else macd_fast - macd_slow
        signal = None if macd is None else self.macd_signal.update(macd)

        previous_macd = self.previous_macd
        previous_signal = self.previous_macd_signal
        self.previous_close = close
        if macd is not None:
            self.previous_macd = macd
        if signal is not None:
            self.previous_macd_signal = signal

        ready = all(
            value is not None
            for value in (fast, slow, rsi, atr, macd, signal, previous_macd, previous_signal)
        )
        if not trade:
            return
        side = self._open_side()
        if self._exit_pending:
            if self._latch_exit(side is not None):
                return
            side = None
        if side is not None and self._average_entry() is None:
            # Net position without a strategy position record: exit rather than hold.
            self._latch_exit(True)
            return
        if not ready or self._has_pending_orders():
            return

        if side is not None and self._manage_open_position(bar, prior_close, side):
            return
        action = fmz_signal(fast, slow, rsi, macd, signal, previous_macd, previous_signal)
        if side == "LONG" and fast < slow:
            self._latch_exit(True)
        elif side == "SHORT" and fast > slow:
            self._latch_exit(True)
        elif side is None and action == "LONG":
            self._enter(OrderSide.BUY, close, atr)
        elif side is None and action == "SHORT":
            self._enter(OrderSide.SELL, close, atr)

    def _open_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return None

    def _enter(self, side: OrderSide, close: float, atr: float) -> None:
        multiplier = risk_size_multiplier(atr, float(self.config.order_fraction))
        quantity = self._quantity(close, multiplier)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float, size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations.

        ``size_multiplier`` is the bounded (0, 1] source ATR-risk multiplier.
        """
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
                strategy_size_multiplier=size_multiplier,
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
                     "strategy_size_multiplier": size_multiplier,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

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

    def _open_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

    def _average_entry(self) -> float | None:
        position = self._open_position()
        if position is None:
            return None
        entry = float(position.avg_px_open)
        return entry if entry > 0.0 else None

    def _manage_open_position(self, bar: Bar, prior_close: float | None, side: str) -> bool:
        entry_price = self._average_entry()
        if entry_price is None:
            self._latch_exit(True)
            return True
        stop, first_target, initial_second_target = initial_risk_levels(
            entry_price,
            side,
            self.config.stop_loss_pct,
            self.config.first_take_profit_pct,
            self.config.second_take_profit_pct,
        )
        if not self.partial_take_profit_triggered:
            self.second_take_profit_price = initial_second_target
        high = bar.high.as_double()
        low = bar.low.as_double()
        stop_hit = (
            (prior_close is not None and prior_close <= stop) or low <= stop
            if side == "LONG"
            else (prior_close is not None and prior_close >= stop) or high >= stop
        )
        if stop_hit:
            self._latch_exit(True)
            return True

        first_hit = (
            (prior_close is not None and prior_close >= first_target) or high >= first_target
            if side == "LONG"
            else (prior_close is not None and prior_close <= first_target) or low <= first_target
        )
        if not self.partial_take_profit_triggered and first_hit:
            self.second_take_profit_price = adjusted_second_target(high if side == "LONG" else low, side)
            self.partial_take_profit_triggered = True
            self._submit_partial_take_profit(side)
            return True

        assert self.second_take_profit_price is not None
        second_hit = (
            (prior_close is not None and prior_close >= self.second_take_profit_price)
            or high >= self.second_take_profit_price
            if side == "LONG"
            else (prior_close is not None and prior_close <= self.second_take_profit_price)
            or low <= self.second_take_profit_price
        )
        if second_hit:
            self._latch_exit(True)
            return True
        return False

    def _submit_partial_take_profit(self, side: str) -> None:
        """Reduce-only partial close sized from the current actual position."""
        assert self.instrument is not None
        position = self._open_position()
        if position is None:
            return
        if self.config.first_take_profit_qty_pct >= 100.0:
            self._latch_exit(True)
            return
        raw_quantity = float(position.quantity) * self.config.first_take_profit_qty_pct / 100.0
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"Calculated partial quantity is invalid: {raw_quantity}")
            return
        if quantity.as_double() <= 0.0:
            self.log.warning(f"Partial quantity rounds to zero: {raw_quantity}")
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL if side == "LONG" else OrderSide.BUY,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_position_opened(self, event) -> None:
        self.partial_take_profit_triggered = False
        self.second_take_profit_price = None

    def on_position_closed(self, event) -> None:
        self.partial_take_profit_triggered = False
        self.second_take_profit_price = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.macd_fast.reset()
        self.macd_slow.reset()
        self.macd_signal.reset()
        self.rsi.reset()
        self.atr.reset()
        self.previous_close = None
        self.previous_macd = None
        self.previous_macd_signal = None
        self.partial_take_profit_triggered = False
        self.second_take_profit_price = None
        self._exit_pending = False
