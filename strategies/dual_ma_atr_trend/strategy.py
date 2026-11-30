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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ma-atr-trend"


def _bullish_crossover(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
) -> bool:
    """Return whether the fast average crossed above the slow average."""
    return fast > slow and previous_fast <= previous_slow


def _take_profit_price(
    close: float,
    take_profit_mode: str,
    take_profit_percent: float,
    take_profit_pips: float,
    tick_size: float,
) -> float:
    """Return the source limit price refreshed from the current close."""
    if take_profit_mode == "percentage":
        return close * (1.0 + take_profit_percent / 100.0)
    if take_profit_mode == "pips":
        return close + take_profit_pips * tick_size
    raise ValueError("take_profit_mode must be 'percentage' or 'pips'")


def stop_loss_breached(*, low: float, average_entry: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the long percent stop.

    Compared scaled by 100 so an exact boundary touch is not lost to float error.
    """
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


def _trailing_stop_price(high: float, take_profit_pips: float, tick_size: float) -> float:
    """Return the source stop price, which is refreshed without ratcheting."""
    return high - take_profit_pips * tick_size


class DualMaAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration; the legacy balance ``notional_fraction`` became managed sizing."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 21
    slow_ma_length: PositiveInt = 49
    take_profit_mode: str = "percentage"
    take_profit_percent: PositiveFloat = 7.0
    take_profit_pips: PositiveFloat = 50.0
    trailing_take_profit_enabled: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 50
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DualMaAtrTrend(Strategy):
    """Trade long daily bullish SMA crosses with the source's dynamic exit.

    The FMZ selector defaults to Strategy 1, so this port implements that
    active branch. Its limit or optional stop is recalculated on every close;
    a take-profit exit leaves the strategy flat until another bullish cross.
    """

    def __init__(self, config: DualMaAtrTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.take_profit_mode not in {"percentage", "pips"}:
            raise ValueError("take_profit_mode must be 'percentage' or 'pips'")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_length))
        self._previous_fast: float | None = None
        self._previous_slow: float | None = None
        self._exit_price = 0.0
        self._exit_pending = False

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
        if self._exit_pending or (
            is_long and (self._exit_touched(bar) or self._stop_breached(bar))
        ):
            self._latch_exit()
            self._exit_price = 0.0
            self._advance_signal(bar.close.as_double())
            return

        crossed = self._advance_signal(bar.close.as_double())
        if crossed and not is_long and not self._has_pending():
            self._enter(bar.close.as_double())

        if is_long or crossed:
            self._refresh_exit(bar)

    def _advance_signal(self, close: float) -> bool:
        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        if not self._fast_ma.initialized or not self._slow_ma.initialized:
            return False
        fast = float(self._fast_ma.value)
        slow = float(self._slow_ma.value)
        crossed = False
        if self._previous_fast is not None and self._previous_slow is not None:
            crossed = _bullish_crossover(self._previous_fast, self._previous_slow, fast, slow)
        self._previous_fast = fast
        self._previous_slow = slow
        return crossed

    def _refresh_exit(self, bar: Bar) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        if self.config.trailing_take_profit_enabled:
            self._exit_price = _trailing_stop_price(
                bar.high.as_double(),
                float(self.config.take_profit_pips),
                tick_size,
            )
            return
        self._exit_price = _take_profit_price(
            bar.close.as_double(),
            self.config.take_profit_mode,
            float(self.config.take_profit_percent),
            float(self.config.take_profit_pips),
            tick_size,
        )

    def _exit_touched(self, bar: Bar) -> bool:
        if self._exit_price <= 0.0:
            return False
        if self.config.trailing_take_profit_enabled:
            return bar.low.as_double() <= self._exit_price
        return bar.high.as_double() >= self._exit_price

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars."""
        average = self._average_entry()
        if average is None:
            return False
        return stop_loss_breached(
            low=bar.low.as_double(),
            average_entry=average,
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if self.portfolio.is_net_long(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
                reduce_only=False,
            ),
        )

    def _quantity(self, price: float):
        """Size one opening from config budget, capped by the Runtime exposure snapshot."""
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._previous_fast = None
        self._previous_slow = None
        self._exit_price = 0.0
        self._exit_pending = False
