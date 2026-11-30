from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbUpperCrossPctTrailFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.2
    stop_loss_pct: PositiveFloat = 7.5
    trail_activate_pct: PositiveFloat = 5.0
    trail_offset_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90


class BbUpperCrossPctTrailFlip(Strategy):
    """BB upper/lower close crossover with percent loss and trailing stop.

    FMZ index 4494 (布林带突破趋势跟踪策略Bollinger-Band-Breakout-Trend-Following-
    Strategy.md). Pine: ``crossover(close, upper)`` long; ``crossunder(close, lower)``
    short. ``strategy.exit`` every bar uses ``loss = close*0.075``,
    ``trail_points = close*0.05``, ``trail_offset = close*0.005`` (mintick-normalized
    percent of the current close). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Pine ``qty = initial_capital/close*leverage`` replaced by ``notional_fraction``.
    """

    def __init__(self, config: BbUpperCrossPctTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_active = False
        self._side = "flat"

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
        long_sig, short_sig, close, high, low = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_trail_from_position(long=is_long)
            if self._manage_trail(high, low, close, long=is_long):
                is_long = is_short = False

        if self._has_pending():
            return

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        self._closes.append(close)
        bands = self._bands()
        long_sig = short_sig = False
        if bands is not None:
            _, upper, lower = bands
            if prior_close is not None and prior_upper is not None and prior_lower is not None:
                long_sig = crossed_over(prior_close, prior_upper, close, upper)
                short_sig = crossed_under(prior_close, prior_lower, close, lower)
            self._prev_upper = upper
            self._prev_lower = lower
        self._prev_close = close
        if not trade:
            return False, False, close, high, low
        return long_sig, short_sig, close, high, low

    def _open(self, side: str, entry: float) -> None:
        qty = self._qty(entry)
        if qty is None:
            return
        self._entry_price = entry
        self._trail_peak = entry
        self._trail_active = False
        self._side = side
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=qty,
            ),
        )

    def _manage_trail(self, high: float, low: float, close: float, *, long: bool) -> bool:
        loss = close * (float(self.config.stop_loss_pct) / 100.0)
        activate = close * (float(self.config.trail_activate_pct) / 100.0)
        offset = close * (float(self.config.trail_offset_pct) / 100.0)
        if long:
            hard_stop = self._entry_price - loss
            self._trail_peak = max(self._trail_peak, high)
            if not self._trail_active and (self._trail_peak - self._entry_price) >= activate:
                self._trail_active = True
            trail_stop = self._trail_peak - offset if self._trail_active else hard_stop
            stop_price = max(hard_stop, trail_stop)
            if low <= stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trail()
                return True
        else:
            hard_stop = self._entry_price + loss
            self._trail_peak = min(self._trail_peak, low) if self._trail_peak > 0.0 else low
            if not self._trail_active and (self._entry_price - self._trail_peak) >= activate:
                self._trail_active = True
            trail_stop = self._trail_peak + offset if self._trail_active else hard_stop
            stop_price = min(hard_stop, trail_stop)
            if high >= stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_trail()
                return True
        return False

    def _refresh_trail_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        self._entry_price = entry
        self._side = "long" if long else "short"
        if self._trail_peak <= 0.0:
            self._trail_peak = entry

    def _clear_trail(self) -> None:
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_active = False
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-cross-pct-trail-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-cross-pct-trail-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._clear_trail()
