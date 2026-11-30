from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-wma-dual-exit-trailing-stop"


class EmaWmaDualExitTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 10
    wma_period: PositiveInt = 20
    pip_units: PositiveFloat = 20.0
    tick_multiplier: PositiveFloat = 10.0
    first_exit_fraction: PositiveFloat = 0.01
    buy_enabled: bool = True
    sell_enabled: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaWmaDualExitTrailingStop(Strategy):
    """EMA/WMA crossover with two targets and a bar-driven trailing stop.

    This ports FMZ strategy 439360. The Pine source closes one percent at the
    first target, despite its prose describing fifty percent. Price distance is
    ``pip_units * tick_multiplier * price_increment``. The remaining position
    targets twice that distance, while its stop follows the source open-based
    trailing calculation after the first target is crossed.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    entry-fixed stop (trailing after the first target) is the loss exit; an
    open position without recorded levels (e.g. after restart) rebuilds them
    from the actual average fill. A stop or second-target hit cancels orders
    and latches reduce-only closes until actually flat with no working orders.
    The first-target partial exit is reduce-only from the actual position.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart level
    rebuild and exit latch.
    """

    def __init__(self, config: EmaWmaDualExitTrailingStopConfig) -> None:
        super().__init__(config)
        if int(config.ema_period) < 1 or int(config.wma_period) < 1:
            raise ValueError("moving-average periods must be positive")
        if not 0.0 < float(config.first_exit_fraction) < 1.0:
            raise ValueError("first_exit_fraction must be between 0 and 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.pip_units) < 0.1 or float(config.tick_multiplier) < 0.1:
            raise ValueError("pip_units and tick_multiplier must be >= 0.1")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_seed: deque[float] = deque(maxlen=int(config.ema_period))
        self._wma_values: deque[float] = deque(maxlen=int(config.wma_period))
        self._ema: float | None = None
        self._prev_ema: float | None = None
        self._prev_wma: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._first_target = 0.0
        self._second_target = 0.0
        self._trailing_stop: float | None = None
        self._previous_open: float | None = None
        self._first_exit_taken = False
        self._base_bars: list[Bar] = []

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
            signal_bar = self._aggregate_bar(data)
            if signal_bar is not None:
                self._advance(signal_bar, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal_bar = self._aggregate_bar(bar)
        if signal_bar is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and not self._exit_pending:
            if self._stop_price <= 0.0:
                self._rebuild_levels(long=is_long)
            if not self._exit_pending:
                self._manage_position(signal_bar, long=is_long)

        long_signal, short_signal = self._advance(signal_bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if is_long or is_short or self._has_pending():
            return
        close = signal_bar.close.as_double()
        if long_signal and self.config.buy_enabled:
            if self._enter(OrderSide.BUY, close):
                self._set_levels(long=True, entry=close)
        elif short_signal and self.config.sell_enabled:
            if self._enter(OrderSide.SELL, close):
                self._set_levels(long=False, entry=close)

    def _rebuild_levels(self, *, long: bool) -> None:
        """Rebuild lost stop/target state from the actual average fill, else latch an exit."""
        positions = self._open_positions()
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            self._exit_pending = True
            return
        self._set_levels(long=long, entry=avg)

    def _aggregate_bar(self, bar: Bar) -> Bar | None:
        """Combine nine source base bars into one FMZ 45-minute signal bar."""
        self._base_bars.append(bar)
        interval_ns = 45 * 60 * 1_000_000_000
        if bar.ts_event % interval_ns != 0:
            return None
        bars = self._base_bars
        self._base_bars = []
        return Bar(
            bar_type=self.signal_bar_type,
            open=bars[0].open,
            high=max((item.high for item in bars), key=lambda price: price.as_double()),
            low=min((item.low for item in bars), key=lambda price: price.as_double()),
            close=bars[-1].close,
            volume=bars[-1].volume,
            ts_event=bars[-1].ts_event,
            ts_init=bars[-1].ts_init,
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        previous_ema = self._prev_ema
        previous_wma = self._prev_wma
        averages = self._update_averages(close)
        long_signal = short_signal = False
        if averages is None:
            return long_signal, short_signal
        ema, wma = averages
        if trade and previous_ema is not None and previous_wma is not None:
            long_signal = previous_ema <= previous_wma and ema > wma
            short_signal = previous_ema >= previous_wma and ema < wma
        self._prev_ema = ema
        self._prev_wma = wma
        return long_signal, short_signal

    def _update_averages(self, close: float) -> tuple[float, float] | None:
        self._wma_values.append(close)
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == int(self.config.ema_period):
                self._ema = sum(self._ema_seed) / len(self._ema_seed)
        else:
            alpha = 2.0 / (int(self.config.ema_period) + 1.0)
            self._ema = alpha * close + (1.0 - alpha) * self._ema

        if self._ema is None or len(self._wma_values) < int(self.config.wma_period):
            return None
        return self._ema, self._weighted_average(self._wma_values)

    @staticmethod
    def _weighted_average(values) -> float:
        sequence = list(values)
        denominator = len(sequence) * (len(sequence) + 1) / 2.0
        return sum((index + 1) * value for index, value in enumerate(sequence)) / denominator

    def _set_levels(self, *, long: bool, entry: float) -> None:
        assert self.instrument is not None
        distance = (
            float(self.config.pip_units)
            * float(self.config.tick_multiplier)
            * self.instrument.price_increment.as_double()
        )
        direction = 1.0 if long else -1.0
        self._entry_price = entry
        self._stop_price = entry - direction * distance
        self._first_target = entry + direction * distance
        self._second_target = entry + direction * distance * 2.0
        self._trailing_stop = None
        self._previous_open = None
        self._first_exit_taken = False

    def _manage_position(self, bar: Bar, *, long: bool) -> None:
        if self._stop_price <= 0.0:
            return
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        distance = abs(self._first_target - self._entry_price)

        candidate = (
            max(self._first_target, open_price) - distance
            if long
            else min(self._first_target, open_price) + distance
        )
        if self._trailing_stop is None:
            trailing = candidate
        elif self._previous_open is not None and (
            self._previous_open > self._trailing_stop
            if long
            else self._previous_open < self._trailing_stop
        ):
            trailing = max(candidate, self._trailing_stop) if long else min(candidate, self._trailing_stop)
        else:
            trailing = candidate
        self._trailing_stop = trailing
        self._previous_open = open_price

        stop_hit = low <= self._stop_price if long else high >= self._stop_price
        second_hit = high >= self._second_target if long else low <= self._second_target
        if stop_hit or second_hit:
            self._exit_pending = True
            self._clear_levels()
            return

        first_hit = high > self._first_target if long else low < self._first_target
        gap_allows_trail = open_price <= self._first_target if long else open_price >= self._first_target
        if first_hit and not self._first_exit_taken:
            self._submit_partial_exit(long=long)
            self._first_exit_taken = True
        if first_hit and gap_allows_trail:
            self._stop_price = (
                min(self._entry_price, trailing) if long else max(self._entry_price, trailing)
            )

    def _submit_partial_exit(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions or self.instrument is None:
            return
        raw = float(positions[0].quantity) * float(self.config.first_exit_fraction)
        try:
            quantity = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if float(quantity) <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_levels()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _clear_levels(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._first_target = 0.0
        self._second_target = 0.0
        self._trailing_stop = None
        self._previous_open = None
        self._first_exit_taken = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema_seed.clear()
        self._wma_values.clear()
        self._ema = None
        self._prev_ema = None
        self._prev_wma = None
        self._base_bars.clear()
        self._clear_levels()
        self._exit_pending = False
