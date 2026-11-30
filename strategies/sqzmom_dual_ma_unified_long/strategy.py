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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sqzmom-dual-ma-unified-long"
# The source has exactly two independent long legs (scalp and swing).
MAX_LEGS = 2


def population_mean_std(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, sqrt(variance)


def simple_mean(values: list[float]) -> float:
    return sum(values) / len(values)


def linear_regression_last(values: list[float]) -> float:
    count = len(values)
    if count < 2:
        raise ValueError("values must contain at least two numbers")
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance
    fitted_deviation = mean_deviation + slope * ((count - 1) - mean_x)
    return offset + fitted_deviation


def true_range(high: float, low: float, previous_close: float | None) -> float:
    if previous_close is None:
        return high - low
    return max(high - low, abs(high - previous_close), abs(low - previous_close))


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SqzmomDualMaUnifiedLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    scalp_fast: PositiveInt = 5
    scalp_slow: PositiveInt = 15
    swing_fast: PositiveInt = 20
    swing_slow: PositiveInt = 50
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 1.5
    use_true_range: bool = True
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SqzmomDualMaUnifiedLong(Strategy):
    """Scalp EMA and swing SMA crosses filtered by LazyBear squeeze momentum.

    FMZ index 3667 (Multi-Timeframe-Unified-Strategy-Based-on-Quantitative-Momentum-and-Convergence-Divergence.md).
    Separate scalp (EMA5/15) and swing (SMA20/50) long legs enter on crossover when
    squeeze momentum ``val > 0`` and ``not noSqz``; close leg on crossunder with
    ``val < 0``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17: initial port.

    Strategy Refactor V3 (2026-09-26): each leg is an exposure-increasing order sized by
    the shared managed capital-fraction decision with the Runtime exposure snapshot (the
    source per-leg account-balance ``leg_notional_fraction`` 0.15 maps to ``leverage x
    order_fraction``). The source bounds the legs to two, so ``order_fraction x 2`` must
    fit the envelope; when both legs open on one bar the second leg counts the first
    leg's submitted notional as reserved (the first order is excluded from the snapshot
    so it is counted once). A leg exit sells that leg's recorded quantity reduce-only
    (never a newly sized quantity); the last leg closes the whole position. The added
    ``stop_loss_pct`` loss exit (not in the source) closes the whole position reduce-only
    when a completed bar low breaches the percentage below the actual average entry;
    a position without leg state (restart) or an unexpected short is closed the same
    way, and the exit latches until flat with nothing pending.
    """

    def __init__(self, config: SqzmomDualMaUnifiedLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if config.order_fraction * MAX_LEGS > config.max_total_exposure_fraction + 1e-12:
            raise ValueError("order_fraction x 2 legs exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._scalp_fast = ExponentialMovingAverage(int(config.scalp_fast))
        self._scalp_slow = ExponentialMovingAverage(int(config.scalp_slow))
        self._swing_fast = SimpleMovingAverage(int(config.swing_fast))
        self._swing_slow = SimpleMovingAverage(int(config.swing_slow))
        bb_len = int(config.bb_length)
        kc_len = int(config.kc_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._kc_closes: deque[float] = deque(maxlen=kc_len)
        self._highs: deque[float] = deque(maxlen=kc_len)
        self._lows: deque[float] = deque(maxlen=kc_len)
        self._linreg_inputs: deque[float] = deque(maxlen=kc_len)
        self._ranges: deque[float] = deque(maxlen=kc_len)
        self._prev_close: float | None = None
        self._prev_scalp_fast: float | None = None
        self._prev_scalp_slow: float | None = None
        self._prev_swing_fast: float | None = None
        self._prev_swing_slow: float | None = None
        self._momentum = 0.0
        self._scalp_open = False
        self._swing_open = False
        self._leg_qty: dict[str, object] = {}
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        if not in_position and not self._has_pending():
            # Rejected or externally closed legs: reconcile leg state with the account.
            self._clear_legs()
        legs_known = self._scalp_open or self._swing_open
        stop_hit = in_position and (not is_long or not legs_known or self._stop_hit(bar))
        if self._exit_pending or stop_hit:
            self._clear_legs()
            if self._latch_exit(in_position):
                return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()

        scalp_close = self._scalp_open and signals["scalp_sell"]
        swing_close = self._swing_open and signals["swing_sell"]
        if scalp_close or swing_close:
            remaining = (self._scalp_open and not scalp_close) or (self._swing_open and not swing_close)
            if remaining:
                self._close_leg("scalp" if scalp_close else "swing")
            else:
                self.close_all_positions(iid, reduce_only=True)
                self._leg_qty.clear()
            if scalp_close:
                self._scalp_open = False
            if swing_close:
                self._swing_open = False

        prior_legs: list[tuple[str, float]] = []
        if signals["scalp_buy"] and not self._scalp_open:
            if self._open_leg("scalp", close, prior_legs):
                self._scalp_open = True
        if signals["swing_buy"] and not self._swing_open:
            if self._open_leg("swing", close, prior_legs):
                self._swing_open = True

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        range_value = (
            true_range(high, low, self._prev_close)
            if self.config.use_true_range
            else high - low
        )
        self._prev_close = close

        prev_scalp_fast = self._prev_scalp_fast
        prev_scalp_slow = self._prev_scalp_slow
        prev_swing_fast = self._prev_swing_fast
        prev_swing_slow = self._prev_swing_slow

        self._scalp_fast.update_raw(close)
        self._scalp_slow.update_raw(close)
        self._swing_fast.update_raw(close)
        self._swing_slow.update_raw(close)
        self._closes.append(close)
        self._kc_closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        bb_len = int(self.config.bb_length)
        kc_len = int(self.config.kc_length)
        if (
            not self._scalp_fast.initialized
            or not self._scalp_slow.initialized
            or not self._swing_fast.initialized
            or not self._swing_slow.initialized
            or len(self._closes) < bb_len
            or len(self._kc_closes) < kc_len
        ):
            return None

        scalp_fast = float(self._scalp_fast.value)
        scalp_slow = float(self._scalp_slow.value)
        swing_fast = float(self._swing_fast.value)
        swing_slow = float(self._swing_slow.value)

        if prev_scalp_fast is None:
            self._prev_scalp_fast = scalp_fast
            self._prev_scalp_slow = scalp_slow
            self._prev_swing_fast = swing_fast
            self._prev_swing_slow = swing_slow
            return None

        basis, deviation = population_mean_std(list(self._closes))
        bb_upper = basis + float(self.config.bb_mult) * deviation
        bb_lower = basis - float(self.config.bb_mult) * deviation
        self._ranges.append(range_value)
        range_ma = simple_mean(list(self._ranges))
        kc_ma = simple_mean(list(self._kc_closes))
        kc_upper = kc_ma + float(self.config.kc_mult) * range_ma
        kc_lower = kc_ma - float(self.config.kc_mult) * range_ma

        sqz_on = bb_lower > kc_lower and bb_upper < kc_upper
        sqz_off = bb_lower < kc_lower and bb_upper > kc_upper
        no_sqz = not sqz_on and not sqz_off

        avg_price = (max(self._highs) + min(self._lows)) / 2.0
        self._linreg_inputs.append(close - avg_price)
        if len(self._linreg_inputs) < kc_len:
            self._prev_scalp_fast = scalp_fast
            self._prev_scalp_slow = scalp_slow
            self._prev_swing_fast = swing_fast
            self._prev_swing_slow = swing_slow
            return None

        self._momentum = linear_regression_last(list(self._linreg_inputs))
        val = self._momentum
        squeeze_ok = not no_sqz

        scalp_buy = scalp_sell = swing_buy = swing_sell = False
        if trade:
            scalp_buy = (
                squeeze_ok
                and val > 0.0
                and crossed_over(prev_scalp_fast, prev_scalp_slow, scalp_fast, scalp_slow)
            )
            scalp_sell = squeeze_ok and val < 0.0 and crossed_under(
                prev_scalp_fast, prev_scalp_slow, scalp_fast, scalp_slow
            )
            swing_buy = (
                squeeze_ok
                and val > 0.0
                and crossed_over(prev_swing_fast, prev_swing_slow, swing_fast, swing_slow)
            )
            swing_sell = squeeze_ok and val < 0.0 and crossed_under(
                prev_swing_fast, prev_swing_slow, swing_fast, swing_slow
            )

        self._prev_scalp_fast = scalp_fast
        self._prev_scalp_slow = scalp_slow
        self._prev_swing_fast = swing_fast
        self._prev_swing_slow = swing_slow

        if not trade:
            return None
        return {
            "scalp_buy": scalp_buy,
            "scalp_sell": scalp_sell,
            "swing_buy": swing_buy,
            "swing_sell": swing_sell,
        }

    def _open_leg(self, leg: str, price: float, prior_legs: list[tuple[str, float]]) -> bool:
        quantity = self._qty(price, tuple(prior_legs))
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        self._leg_qty[leg] = quantity
        prior_legs.append(
            (str(order.client_order_id), float(quantity) * price * float(self.instrument.multiplier)),
        )
        return True

    def _close_leg(self, leg: str) -> None:
        """Sell the leg's recorded quantity reduce-only, capped at the held position."""
        iid = self.config.instrument_id
        quantity = self._leg_qty.pop(leg, None)
        positions = self.cache.positions_open(instrument_id=iid, strategy_id=self.id)
        if quantity is None or not positions:
            self.close_all_positions(iid, reduce_only=True)
            self._leg_qty.clear()
            return
        held = positions[0].quantity
        if float(quantity) > float(held):
            quantity = held
        self.submit_order(
            self.order_factory.market(
                instrument_id=iid,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _clear_legs(self) -> None:
        self._scalp_open = False
        self._swing_open = False
        self._leg_qty.clear()

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, prior_legs: tuple[tuple[str, float], ...] = ()):
        """Size one leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier legs are excluded from the snapshot and added back explicitly at their
        submitted notional so a leg is counted exactly once whether or not the Runtime
        has already reserved it.
        """
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._scalp_fast.reset()
        self._scalp_slow.reset()
        self._swing_fast.reset()
        self._swing_slow.reset()
        self._closes.clear()
        self._kc_closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._linreg_inputs.clear()
        self._ranges.clear()
        self._prev_close = None
        self._prev_scalp_fast = None
        self._prev_scalp_slow = None
        self._prev_swing_fast = None
        self._prev_swing_slow = None
        self._momentum = 0.0
        self._scalp_open = False
        self._swing_open = False
        self._leg_qty.clear()
        self._exit_pending = False
