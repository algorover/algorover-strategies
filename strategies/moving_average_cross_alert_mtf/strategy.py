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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def fmz_signal(
    previous_short: float,
    previous_long: float,
    short: float,
    long: float,
    previous_close: float,
    close: float,
) -> str | None:
    """Return the PineScript entry direction for the completed bar."""
    crossed_up = short > long and previous_short < previous_long
    crossed_down = short < long and previous_short > previous_long
    if crossed_up and close > previous_close:
        return "LONG"
    if crossed_down and close < previous_close:
        return "SHORT"
    return None


class _RollingWindow:
    """Store a fixed window for the non-exponential average variants."""

    def __init__(self, period: int, ma_type: int) -> None:
        self.period = period
        self.ma_type = ma_type
        self.values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        values = tuple(self.values)
        if self.ma_type == 1:
            return sum(values) / self.period
        if self.ma_type == 3:
            denominator = self.period * (self.period + 1) / 2
            return sum((index + 1) * item for index, item in enumerate(values)) / denominator

        x_mean = (self.period - 1) / 2
        y_mean = sum(values) / self.period
        denominator = sum((index - x_mean) ** 2 for index in range(self.period))
        slope = sum(
            (index - x_mean) * (item - y_mean)
            for index, item in enumerate(values)
        ) / denominator
        return y_mean + slope * ((self.period - 1) - x_mean)

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _MovingAverage:
    """Expose one interface for the four FMZ moving-average calculations."""

    def __init__(self, period: int, ma_type: int) -> None:
        self.indicator = (
            ExponentialMovingAverage(period)
            if ma_type == 2
            else _RollingWindow(period, ma_type)
        )

    @property
    def initialized(self) -> bool:
        return self.indicator.initialized

    @property
    def value(self) -> float:
        return self.indicator.value

    def update_raw(self, value: float) -> None:
        self.indicator.update_raw(value)

    def reset(self) -> None:
        self.indicator.reset()


STRATEGY_SLUG = "moving-average-cross-alert-mtf"


class MovingAverageCrossAlertMtfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ multi-timeframe moving-average migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    short_period: PositiveInt = 50
    long_period: PositiveInt = 100
    ma_type: PositiveInt = 2
    price_source: str = "close"
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1286381
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.1544


class MovingAverageCrossAlertMtf(Strategy):
    """Bar-based migration of FMZ strategy 365314 using its default resolution mode.

    The legacy fixed order quantity (and its doubled reversal order) is replaced by the
    shared capital-fraction sizing.

    Managed runtime contract (Strategy Refactor V3): openings are sized by the shared
    capital-fraction decision with the Runtime exposure snapshot. A reversal closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches until flat with nothing pending; no entry on that path.
    """

    _PRICE_SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: MovingAverageCrossAlertMtfConfig) -> None:
        super().__init__(config)
        if config.short_period >= config.long_period:
            raise ValueError("Short period must be less than long period")
        if config.ma_type not in {1, 2, 3, 4}:
            raise ValueError("MA type must be between 1 and 4")
        if config.price_source not in self._PRICE_SOURCES:
            raise ValueError(f"Unsupported price source: {config.price_source}")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.short_average = _MovingAverage(config.short_period, config.ma_type)
        self.long_average = _MovingAverage(config.long_period, config.ma_type)
        self.previous_short: float | None = None
        self.previous_long: float | None = None
        self.previous_close: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        direction = self._update_signal(bar)
        if self._risk_exit(bar):
            return
        if direction is None or self._has_pending():
            return
        side = OrderSide.BUY if direction == "LONG" else OrderSide.SELL
        self._reverse_to(side, bar.close.as_double())

    def _update_signal(self, bar: Bar) -> str | None:
        """Advance the averages and return the completed-bar ``LONG``/``SHORT`` entry."""
        return self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        price = self._price(bar)
        self.short_average.update_raw(price)
        self.long_average.update_raw(price)
        if not self.short_average.initialized or not self.long_average.initialized:
            self.previous_close = close
            return None

        short = self.short_average.value
        long = self.long_average.value
        previous_short = self.previous_short
        previous_long = self.previous_long
        previous_close = self.previous_close
        self.previous_short = short
        self.previous_long = long
        self.previous_close = close
        if not trade or previous_short is None or previous_long is None or previous_close is None:
            return None
        return fmz_signal(
            previous_short,
            previous_long,
            short,
            long,
            previous_close,
            close,
        )

    def _price(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.price_source
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2
        if source == "hlc3":
            return (high + low + close) / 3
        if source == "hlcc4":
            return (high + low + 2 * close) / 4
        if source == "ohlc4":
            return (open_price + high + low + close) / 4
        return close

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.short_average.reset()
        self.long_average.reset()
        self.previous_short = None
        self.previous_long = None
        self.previous_close = None
        self._exit_pending = False
        self._deferred_entry = None
