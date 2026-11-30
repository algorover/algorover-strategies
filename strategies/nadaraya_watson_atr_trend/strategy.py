from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import pow

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nadaraya-watson-atr-trend"


class _PineEma:
    """Calculate Pine EMA values with the first source value as the seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, source: float) -> float:
        if self.value is None:
            self.value = source
        else:
            self.value = self.alpha * source + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _kernel_regression(
    closes: list[float],
    *,
    size: int,
    bandwidth: int,
    relative_weighting: float,
    start_regression: int,
) -> float | None:
    """Return the Pine kernel estimate from closes ordered newest first."""
    sample_count = size + start_regression + 1
    if len(closes) < sample_count:
        return None
    weighted_sum = 0.0
    weight_sum = 0.0
    denominator = float(bandwidth * bandwidth) * 2.0 * relative_weighting
    for index, source in enumerate(closes[:sample_count]):
        weight = pow(1.0 + (index * index) / denominator, -relative_weighting)
        weighted_sum += source * weight
        weight_sum += weight
    return weighted_sum / weight_sum


def _evaluate_bar_signal(
    *,
    high: float,
    low: float,
    yhat: float,
    atr: float,
    multiplier: float,
    prior_closes: list[float],
    position_avg_price: float | None,
    is_long: bool,
) -> str | None:
    """Return the final Pine position instruction after source-order precedence."""
    lower_break = low < yhat - multiplier * atr
    upper_break = high > yhat + multiplier * atr
    stopped = (
        is_long
        and position_avg_price is not None
        and len(prior_closes) >= 3
        and all(close < position_avg_price for close in prior_closes[:3])
    )
    if upper_break:
        return "short"
    if stopped:
        return "flat"
    if lower_break:
        return "long"
    return None


class NadarayaWatsonAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_window: PositiveInt = 10
    relative_weighting: PositiveFloat = 10.0
    start_regression: PositiveInt = 50
    lag: PositiveInt = 2
    stop_loss_bars: PositiveInt = 3
    ema_period: PositiveInt = 46
    atr_period: PositiveInt = 32
    atr_multiplier: PositiveFloat = 2.7
    warmup_days: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class NadarayaWatsonAtrTrend(Strategy):
    """Trade the FMZ Nadaraya-Watson ATR-channel rules on hourly bars.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The source three-close stop
    covers longs only, so ``stop_loss_pct`` closes either side when a completed bar breaches
    that distance from the actual average entry (also after a restart); a net position
    without a strategy position record is closed. Risk exits latch until flat with nothing
    pending.
    """

    def __init__(self, config: NadarayaWatsonAtrTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.lookback_window <= config.lag:
            raise ValueError("lookback_window must be greater than lag")
        if config.stop_loss_bars != 3:
            raise ValueError("stop_loss_bars must remain 3 to match the source")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self.ema = _PineEma(config.ema_period)
        required_closes = config.lookback_window + config.start_regression + 1
        self.closes: deque[float] = deque(maxlen=required_closes)
        self.prior_closes: deque[float] = deque(maxlen=3)
        self.entry_price: float | None = None
        self._pending_entry = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_state(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._pending_entry:
            self.entry_price = open_price
            self._pending_entry = False

        self.atr.update_raw(high, low, close)
        self.ema.update(close)
        self.closes.appendleft(close)
        newest_first = list(self.closes)
        yhat = _kernel_regression(
            newest_first,
            size=self.config.lookback_window,
            bandwidth=self.config.lookback_window,
            relative_weighting=self.config.relative_weighting,
            start_regression=self.config.start_regression,
        )

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                self.entry_price = None
                self.prior_closes.appendleft(close)
                return
            is_long = is_short = False

        if yhat is None or not self.atr.initialized:
            self.prior_closes.appendleft(close)
            return

        instruction = _evaluate_bar_signal(
            high=high,
            low=low,
            yhat=yhat,
            atr=self.atr.value,
            multiplier=self.config.atr_multiplier,
            prior_closes=list(self.prior_closes),
            position_avg_price=self.entry_price,
            is_long=is_long,
        )
        self.prior_closes.appendleft(close)
        if instruction is None or self._has_pending():
            return
        if instruction == "flat":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.entry_price = None
        elif instruction == "long" and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif instruction == "short" and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_state(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self.ema.update(close)
        self.closes.appendleft(close)
        self.prior_closes.appendleft(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._pending_entry = True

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.ema.reset()
        self.closes.clear()
        self.prior_closes.clear()
        self.entry_price = None
        self._pending_entry = False
        self._exit_pending = False
        self._deferred_entry = None
