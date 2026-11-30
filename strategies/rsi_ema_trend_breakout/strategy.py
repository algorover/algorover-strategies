from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ema-trend-breakout"


def stop_breached(*, side: int, average_entry: float, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded stop_loss_pct against the average fill."""
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    if side == -1:
        return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)
    return False


def crossed_above(previous_left: float | None, left: float, previous_right: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""
    return previous_left is not None and previous_left <= previous_right and left > right


def crossed_below(previous_left: float | None, left: float, previous_right: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""
    return previous_left is not None and previous_left >= previous_right and left < right


def entry_signal(
    previous_fast: float | None,
    fast: float,
    previous_medium: float | None,
    medium: float,
    slow: float,
    close: float,
) -> OrderSide | None:
    """Return the source entry direction for one completed bar."""
    if (
        previous_medium is not None
        and crossed_above(previous_fast, fast, previous_medium, medium)
        and fast > slow
        and medium > slow
        and close > slow
    ):
        return OrderSide.BUY
    if (
        previous_medium is not None
        and crossed_below(previous_fast, fast, previous_medium, medium)
        and fast < slow
        and medium < slow
        and close < slow
    ):
        return OrderSide.SELL
    return None


def exit_signal(
    position_side: OrderSide | None,
    previous_rsi: float | None,
    rsi: float,
    overbought: float,
    oversold: float,
    midpoint: float,
) -> bool:
    """Return whether the source RSI condition closes the current position."""
    if position_side == OrderSide.BUY:
        return crossed_below(previous_rsi, rsi, overbought, overbought) and rsi > midpoint
    if position_side == OrderSide.SELL:
        return crossed_above(previous_rsi, rsi, oversold, oversold) and rsi < midpoint
    return False


class WilderRsi:
    """Compute Pine-style RSI with Wilder smoothing on completed closes."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.reset()

    def update(self, close: float) -> None:
        if self._last_close is None:
            self._last_close = close
            return
        change = close - self._last_close
        self._last_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._average_gain = sum(self._seed_gains) / self.period
                self._average_loss = sum(self._seed_losses) / self.period
                self.value = self._calculate()
            return
        self._average_gain = (self._average_gain * (self.period - 1) + gain) / self.period
        self._average_loss = (self._average_loss * (self.period - 1) + loss) / self.period
        self.value = self._calculate()

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._last_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    def _calculate(self) -> float:
        assert self._average_gain is not None
        assert self._average_loss is not None
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + strength))


class RsiEmaTrendBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the RSI and EMA trend breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 9
    medium_ema_period: PositiveInt = 21
    slow_ema_period: PositiveInt = 55
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    rsi_midpoint: PositiveFloat = 50.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.09


class RsiEmaTrendBreakout(Strategy):
    """Preserve the completed-bar behavior of FMZ strategy 435952.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``order_quantity``; position side is read from the portfolio; the one-order
    netting reversal becomes a reduce-only close followed by an opening only once
    flat; RSI exits and shutdown close reduce-only; an added ``stop_loss_pct``
    from the average fill (also covering a restarted position) latches closes.
    """

    def __init__(self, config: RsiEmaTrendBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.medium_ema = ExponentialMovingAverage(config.medium_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.rsi = WilderRsi(config.rsi_period)
        self.previous_fast: float | None = None
        self.previous_medium: float | None = None
        self.previous_rsi: float | None = None
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        prior_fast = self.previous_fast
        prior_medium = self.previous_medium
        prior_rsi = self.previous_rsi
        self._update_indicators(bar)
        # Risk exit runs before indicator readiness and pending-order checks.
        current = self._risk_guard(bar)
        if current is None or not self._indicators_initialized():
            return
        position_side = {1: OrderSide.BUY, -1: OrderSide.SELL}.get(current)

        assert self.rsi.value is not None
        if (
            not self._has_pending_orders()
            and exit_signal(
                position_side,
                prior_rsi,
                self.rsi.value,
                self.config.rsi_overbought,
                self.config.rsi_oversold,
                self.config.rsi_midpoint,
            )
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = entry_signal(
            prior_fast,
            self.fast_ema.value,
            prior_medium,
            self.medium_ema.value,
            self.slow_ema.value,
            bar.close.as_double(),
        )
        if side is None or side == position_side or self._has_pending_orders():
            return
        self._reverse_to(side, current, bar.close.as_double())

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _risk_guard(self, bar: Bar) -> int | None:
        """Run the exit latch and percent stop; return the side, or None while exiting."""
        side = self._current_side()
        if self._exit_pending:
            return None if self._latch_exit(side) else 0
        if side == 0:
            return 0
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or stop_breached(
            side=side, average_entry=float(positions[0].avg_px_open),
            high=bar.high.as_double(), low=bar.low.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        ):
            self._latch_exit(side)
            return None
        return side

    def _latch_exit(self, side: int) -> bool:
        """Cancel orders and keep closing until flat with nothing pending; True while active."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, target: OrderSide, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = (target, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = None
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        pending = self._pending_reversal
        self._pending_reversal = None
        if pending is None or self._exit_pending:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._submit_entry(*pending)

    def _update_indicators(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.medium_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.rsi.update(close)
        if self.fast_ema.initialized:
            self.previous_fast = self.fast_ema.value
        if self.medium_ema.initialized:
            self.previous_medium = self.medium_ema.value
        if self.rsi.initialized:
            self.previous_rsi = self.rsi.value

    def _indicators_initialized(self) -> bool:
        return bool(
            self.fast_ema.initialized
            and self.medium_ema.initialized
            and self.slow_ema.initialized
            and self.rsi.initialized
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        """Submit one managed-size opening from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_ema.reset()
        self.medium_ema.reset()
        self.slow_ema.reset()
        self.rsi.reset()
        self.previous_fast = None
        self.previous_medium = None
        self.previous_rsi = None
        self._exit_pending = False
        self._pending_reversal = None
