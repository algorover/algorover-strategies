from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


def _crossover_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> int:
    """Return 1 for a bullish cross, -1 for a bearish cross, otherwise 0."""
    if fast > slow and previous_fast <= previous_slow:
        return 1
    if fast < slow and previous_fast >= previous_slow:
        return -1
    return 0


def _bracket_prices(
    entry_price: float,
    take_profit_percent: float,
    stop_loss_percent: float,
    *,
    is_long: bool,
) -> tuple[float, float]:
    """Return the take-profit and stop-loss prices for one position."""
    take_profit_fraction = take_profit_percent / 100.0
    stop_loss_fraction = stop_loss_percent / 100.0
    if is_long:
        return (
            entry_price * (1.0 + take_profit_fraction),
            entry_price * (1.0 - stop_loss_fraction),
        )
    return (
        entry_price * (1.0 - take_profit_fraction),
        entry_price * (1.0 + stop_loss_fraction),
    )


class AdaptiveDualMovingAverageCrossoverTpSlConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_length: PositiveInt = 50
    long_ma_length: PositiveInt = 200
    take_profit_percent: PositiveFloat = 2.0
    stop_loss_percent: PositiveFloat = 1.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 9


class AdaptiveDualMovingAverageCrossoverTpSl(Strategy):
    """Trade both directions on a dual-SMA cross with fixed percentage exits.

    The implementation preserves the FMZ PineScript one-hour close-based signal.
    A cross reverses an opposing position, while a bracket exit leaves the
    strategy flat until a later cross occurs.
    """

    def __init__(self, config: AdaptiveDualMovingAverageCrossoverTpSlConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if is_long or is_short:
            self._hold_bars += 1
            if self._hold_bars >= int(self.config.max_hold_bars):
                self.close_all_positions(instrument_id, reduce_only=True)
                self._clear_bracket()
                self._advance_signal(bar.close.as_double())
                return

        if (is_long or is_short) and self._exit_touched(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            is_long=is_long,
        ):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_bracket()
            self._advance_signal(bar.close.as_double())
            return

        signal = self._advance_signal(bar.close.as_double())
        if signal == 0 or self._has_pending():
            return
        if signal > 0 and not is_long:
            if is_short:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, bar.close.as_double())
            self._arm_bracket(bar.close.as_double(), is_long=True)
        elif signal < 0 and not is_short:
            if is_long:
                self.close_all_positions(instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, bar.close.as_double())
            self._arm_bracket(bar.close.as_double(), is_long=False)

    def _advance_signal(self, close: float) -> int:
        self._short_ma.update_raw(close)
        self._long_ma.update_raw(close)
        if not self._short_ma.initialized or not self._long_ma.initialized:
            return 0
        fast = float(self._short_ma.value)
        slow = float(self._long_ma.value)
        signal = 0
        if self._previous_fast is not None and self._previous_slow is not None:
            signal = _crossover_signal(self._previous_fast, self._previous_slow, fast, slow)
        self._previous_fast = fast
        self._previous_slow = slow
        return signal

    def _arm_bracket(self, entry_price: float, *, is_long: bool) -> None:
        self._entry_price = entry_price
        self._take_profit_price, self._stop_loss_price = _bracket_prices(
            entry_price,
            float(self.config.take_profit_percent),
            float(self.config.stop_loss_percent),
            is_long=is_long,
        )
        self._hold_bars = 0

    def _exit_touched(self, *, high: float, low: float, is_long: bool) -> bool:
        if self._entry_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price or low <= self._stop_loss_price
        return low <= self._take_profit_price or high >= self._stop_loss_price

    def _clear_bracket(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_loss_price = 0.0
        self._hold_bars = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-dual-moving-average-crossover-tp-sl",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-dual-moving-average-crossover-tp-sl",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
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
        self._short_ma.reset()
        self._long_ma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._clear_bracket()
