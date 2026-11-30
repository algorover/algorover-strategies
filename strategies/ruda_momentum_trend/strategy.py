from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ruda-momentum-trend"


def body_ratio(open_price: float, high: float, low: float, close: float) -> float:
    """Return the candle body as a fraction of its full range."""
    candle_range = high - low
    if candle_range <= 0.0:
        return 0.0
    return abs(close - open_price) / candle_range


def entry_conditions(
    fast_ema: float,
    slow_ema: float,
    obv: float,
    previous_obv: tuple[float, ...],
    candle_body_ratio: float,
    minimum_body_ratio: float,
) -> bool:
    """Return whether the source's three long-entry filters are all true."""
    return (
        fast_ema > slow_ema
        and len(previous_obv) == 10
        and obv >= max(previous_obv)
        and candle_body_ratio > minimum_body_ratio
    )


def daily_entry_signal(
    current_entry_condition: bool,
    previous_entry_condition: bool | None,
    is_new_day: bool,
) -> bool:
    """Return true only for a false-to-true transition on a new UTC day."""
    return current_entry_condition and previous_entry_condition is False and is_new_day


def exit_conditions(
    close: float,
    fast_ema: float,
    previous_close: float | None,
    low: float,
    stop_price: float | None,
    previous_low: float | None,
) -> tuple[bool, bool]:
    """Return ``(stop_exit, ema_exit)`` using the source's falling-bar guards."""
    stop_exit = (
        stop_price is not None
        and previous_low is not None
        and low < stop_price
        and low < previous_low
    )
    ema_exit = previous_close is not None and close < fast_ema and close < previous_close
    return stop_exit, ema_exit


class RudaMomentumTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_length: PositiveInt = 5
    trend_length: PositiveInt = 21
    minimum_body_ratio: PositiveFloat = 0.50
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.015013
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.018016


class RudaMomentumTrend(Strategy):
    """Port the FMZ Ruda long-only momentum and trend strategy.

    The source evaluates one-hour bars and may enter only on the first bar of
    a UTC day when the complete entry condition changes from false to true.
    Its buy-stop price is at or below the signal market, so it activates
    immediately and is represented by a market order for the next executable
    bar. Source exits are also bar-close decisions executed on the next bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces the fixed
    ``trade_size``; the source stop exit latches reduce-only closes until flat, and a
    position without stop state (e.g. after a restart) is closed rather than held.
    """

    def __init__(self, config: RudaMomentumTrendConfig) -> None:
        super().__init__(config)
        if int(config.momentum_length) >= int(config.trend_length):
            raise ValueError("momentum_length must be less than trend_length")
        if float(config.minimum_body_ratio) > 1.0:
            raise ValueError("minimum_body_ratio must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.momentum_length))
        self._slow_ema = ExponentialMovingAverage(int(config.trend_length))
        self._previous_close: float | None = None
        self._previous_low: float | None = None
        self._previous_obv: deque[float] = deque(maxlen=10)
        self._obv = 0.0
        self._previous_entry_condition: bool | None = None
        self._previous_day_key: int | None = None
        self._stop_price: float | None = None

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
            self._process_bar_state(data, is_flat=True)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        has_pending_orders = self._has_pending_orders()
        state = self._process_bar_state(
            bar,
            is_flat=not in_position and not has_pending_orders,
        )
        if self._exit_pending or (in_position and not self._stop_state_known(is_long)):
            self._latch_exit(in_position)
            return
        if state is None or has_pending_orders:
            return

        entry_signal, previous_close, previous_low, fast_ema = state
        close = bar.close.as_double()
        low = bar.low.as_double()
        if is_long:
            stop_exit, ema_exit = exit_conditions(
                close,
                fast_ema,
                previous_close,
                low,
                self._stop_price,
                previous_low,
            )
            if stop_exit:
                self._latch_exit(True)
            elif ema_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif entry_signal:
            self._stop_price = min(low, bar.open.as_double() * 0.99)
            self._enter_long(close)

    def _process_bar_state(
        self,
        bar: Bar,
        is_flat: bool,
    ) -> tuple[bool, float | None, float | None, float] | None:
        """Advance indicators and return entry and exit decision inputs."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        prior_close = self._previous_close
        prior_low = self._previous_low
        if prior_close is not None:
            if close > prior_close:
                self._obv += volume
            elif close < prior_close:
                self._obv -= volume

        previous_obv = tuple(self._previous_obv)
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        day_key = int(bar.ts_event) // 86_400_000_000_000
        is_new_day = self._previous_day_key is not None and day_key != self._previous_day_key

        self._previous_close = close
        self._previous_low = low
        self._previous_obv.append(self._obv)
        self._previous_day_key = day_key
        if not self._fast_ema.initialized or not self._slow_ema.initialized:
            self._previous_entry_condition = False
            return None

        fast_ema = float(self._fast_ema.value)
        current_entry_condition = is_flat and entry_conditions(
            fast_ema,
            float(self._slow_ema.value),
            self._obv,
            previous_obv,
            body_ratio(open_price, high, low, close),
            float(self.config.minimum_body_ratio),
        )
        entry_signal = daily_entry_signal(
            current_entry_condition,
            self._previous_entry_condition,
            is_new_day,
        )
        self._previous_entry_condition = current_entry_condition
        return entry_signal, prior_close, prior_low, fast_ema

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _stop_state_known(self, is_long: bool) -> bool:
        """A long with a strategy record and a stop level; anything else is closed."""
        if not is_long or self._stop_price is None:
            return False
        return bool(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _enter_long(self, price: float) -> None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._previous_close = None
        self._previous_low = None
        self._previous_obv.clear()
        self._obv = 0.0
        self._previous_entry_condition = None
        self._previous_day_key = None
        self._stop_price = None
        self._exit_pending = False
