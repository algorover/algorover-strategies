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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sqzmom-lb-squeeze-release"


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


def squeeze_color(*, sqz_on: bool, sqz_off: bool) -> str:
    if sqz_off:
        return "aqua"
    if sqz_on:
        return "black"
    return "blue"


def momentum_color(val: float, prev_val: float | None) -> str:
    if val > 0.0:
        if prev_val is not None and val > prev_val:
            return "lime"
        return "green"
    if prev_val is not None and val < prev_val:
        return "red"
    return "maroon"


class SqzmomLbSqueezeReleaseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 14
    bb_mult: PositiveFloat = 2.0
    kc_length: PositiveInt = 16
    kc_mult: PositiveFloat = 1.5
    use_true_range: bool = True
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SqzmomLbSqueezeRelease(Strategy):
    """LazyBear squeeze-momentum release trend follower.

    FMZ index 3117 (基于压缩动量指标的趋势追踪策略Momentum-Squeeze-Breakout-Trend-Tracking-Strategy.md).
    Enter long on squeeze release (aqua) with rising positive momentum (lime); exit when
    momentum fades to green. Short symmetric on red/maroon. Defaults keep
    ``useExtremeOrders=false`` and ``useMomAverage=false``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` sizing replaces Pine
    100% equity sizing.

    Changelog 2026-08-13: initial port.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: SqzmomLbSqueezeReleaseConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        bb_len = int(config.bb_length)
        kc_len = int(config.kc_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._kc_closes: deque[float] = deque(maxlen=kc_len)
        self._highs: deque[float] = deque(maxlen=kc_len)
        self._lows: deque[float] = deque(maxlen=kc_len)
        self._linreg_inputs: deque[float] = deque(maxlen=kc_len)
        self._ranges: deque[float] = deque(maxlen=kc_len)
        self._prev_close: float | None = None
        self._prev_scolor: str | None = None
        self._prev_momentum: float | None = None
        self._momentum = 0.0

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and (not is_long or exiting):
            side = OrderSide.BUY
        elif signals["short"] and (not is_short or exiting):
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        result = self._advance(bar, trade=True)
        if result is None:
            return None
        long_entry, long_exit, short_entry, short_exit = result
        return {"long": long_entry, "short": short_entry, "exit_long": long_exit, "exit_short": short_exit}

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
        self._closes.append(close)
        self._kc_closes.append(close)
        self._highs.append(high)
        self._lows.append(low)

        bb_len = int(self.config.bb_length)
        kc_len = int(self.config.kc_length)
        if len(self._closes) < bb_len or len(self._kc_closes) < kc_len:
            return None

        basis, deviation = population_mean_std(list(self._closes))
        bb_upper = basis + float(self.config.bb_mult) * deviation
        bb_lower = basis - float(self.config.bb_mult) * deviation
        kc_ma = simple_mean(list(self._kc_closes))
        self._ranges.append(range_value)
        range_ma = simple_mean(list(self._ranges))
        kc_upper = kc_ma + float(self.config.kc_mult) * range_ma
        kc_lower = kc_ma - float(self.config.kc_mult) * range_ma

        sqz_on = bb_lower > kc_lower and bb_upper < kc_upper
        sqz_off = bb_lower < kc_lower and bb_upper > kc_upper
        scolor = squeeze_color(sqz_on=sqz_on, sqz_off=sqz_off)

        range_mid = (max(self._highs) + min(self._lows)) / 2.0
        basis_mid = (range_mid + kc_ma) / 2.0
        self._linreg_inputs.append(close - basis_mid)
        if len(self._linreg_inputs) < kc_len:
            return None

        prev_momentum = self._prev_momentum
        self._momentum = linear_regression_last(list(self._linreg_inputs))
        self._prev_momentum = self._momentum
        bcolor = momentum_color(self._momentum, prev_momentum)

        long_entry = long_exit = short_entry = short_exit = False
        if trade and self._prev_scolor is not None:
            long_entry = self._prev_scolor != "aqua" and scolor == "aqua" and bcolor == "lime"
            long_exit = bcolor == "green"
            short_entry = self._prev_scolor != "aqua" and scolor == "aqua" and bcolor == "red"
            short_exit = bcolor == "maroon"

        self._prev_scolor = scolor
        if not trade:
            return None
        return long_entry, long_exit, short_entry, short_exit

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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
        self._closes.clear()
        self._kc_closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._linreg_inputs.clear()
        self._prev_close = None
        self._prev_scolor = None
        self._prev_momentum = None
        self._momentum = 0.0
        self._ranges.clear()
        self._exit_pending = False
        self._deferred_entry = None
