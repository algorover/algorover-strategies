from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SSLChannelState:
    """Calculate Pine-compatible SSL flips and Wilder ATR on completed bars."""

    def __init__(self, ssl_period: int, atr_period: int) -> None:
        if ssl_period <= 0 or atr_period <= 0:
            raise ValueError("indicator periods must be positive")
        self.ssl_period = ssl_period
        self.atr_period = atr_period
        self._highs: deque[float] = deque(maxlen=ssl_period)
        self._lows: deque[float] = deque(maxlen=ssl_period)
        self._atr_seed: list[float] = []
        self._atr: float | None = None
        self._previous_close: float | None = None
        self._trend: int | None = None

    @property
    def atr(self) -> float | None:
        """Return the latest Wilder ATR, or ``None`` during warm-up."""
        return self._atr

    @property
    def trend(self) -> int | None:
        """Return ``1`` for bullish, ``-1`` for bearish, or no established state."""
        return self._trend

    def update(self, *, high: float, low: float, close: float) -> str | None:
        """Consume one bar and return ``BUY``, ``SELL``, or ``None``."""
        if not all(isfinite(value) for value in (high, low, close)) or high < low:
            raise ValueError("bar prices must be finite and internally consistent")

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == self.atr_period:
                self._atr = sum(self._atr_seed) / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        self._highs.append(high)
        self._lows.append(low)
        previous_trend = self._trend
        if len(self._highs) == self.ssl_period:
            sma_high = sum(self._highs) / self.ssl_period
            sma_low = sum(self._lows) / self.ssl_period
            if close > sma_high:
                self._trend = 1
            elif close < sma_low:
                self._trend = -1
        self._previous_close = close

        if previous_trend == -1 and self._trend == 1:
            return "BUY"
        if previous_trend == 1 and self._trend == -1:
            return "SELL"
        return None

    def reset(self) -> None:
        """Reset all rolling values and the persistent SSL direction."""
        self.__init__(self.ssl_period, self.atr_period)


@dataclass
class TranchePosition:
    """Track the source strategy's two-stage exit state for one position."""

    side: str
    entry_price: float
    atr_at_entry: float
    first_tranche_taken: bool = False
    trailing_stop: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        initial_stop_atr: float,
        first_target_atr: float,
        trailing_activation_atr: float,
        trailing_distance_atr: float,
    ) -> str | None:
        """Return ``TAKE_FIRST``, ``EXIT_ALL``, or ``None`` for a completed bar."""
        if self.side == "LONG":
            stop = self.entry_price - initial_stop_atr * self.atr_at_entry
            if self.first_tranche_taken:
                stop = self.entry_price if self.trailing_stop is None else self.trailing_stop
            if low <= stop:
                return "EXIT_ALL"
            if not self.first_tranche_taken:
                target = self.entry_price + first_target_atr * self.atr_at_entry
                if high >= target:
                    self.first_tranche_taken = True
                    return "TAKE_FIRST"
            elif close >= self.entry_price + trailing_activation_atr * self.atr_at_entry:
                candidate = close - trailing_distance_atr * self.atr_at_entry
                self.trailing_stop = candidate if self.trailing_stop is None else max(self.trailing_stop, candidate)
            return None

        stop = self.entry_price + initial_stop_atr * self.atr_at_entry
        if self.first_tranche_taken:
            stop = self.entry_price if self.trailing_stop is None else self.trailing_stop
        if high >= stop:
            return "EXIT_ALL"
        if not self.first_tranche_taken:
            target = self.entry_price - first_target_atr * self.atr_at_entry
            if low <= target:
                self.first_tranche_taken = True
                return "TAKE_FIRST"
        elif close <= self.entry_price - trailing_activation_atr * self.atr_at_entry:
            candidate = close + trailing_distance_atr * self.atr_at_entry
            self.trailing_stop = candidate if self.trailing_stop is None else min(self.trailing_stop, candidate)
        return None


STRATEGY_SLUG = "ssl-channel-dual-tranche-profit"


class SSLChannelDualTrancheProfitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ SSL dual-tranche strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 10
    atr_period: PositiveInt = 14
    initial_stop_atr: PositiveFloat = 1.5
    first_target_atr: PositiveFloat = 1.0
    trailing_activation_atr: PositiveFloat = 2.0
    trailing_distance_atr: PositiveFloat = 1.0
    first_tranche_fraction: PositiveFloat = 0.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SSLChannelDualTrancheProfit(Strategy):
    """Trade SSL flips with a fixed first target and ATR trailing remainder.

    Strategy Refactor V3: the opening order (only when flat) goes through the shared
    managed capital-fraction decision with the Runtime exposure snapshot (replacing the
    account free-balance ``notional_fraction`` 1.0; order_fraction 1.0 at leverage 1 with a
    1.0 envelope, so new entries are rejected while current equity is below initial
    capital). The first-tranche partial close stays reduce-only from the filled entry
    quantity. The ATR stop / break-even / trailing exits and the opposite-signal exit are
    kept; a position without tranche state (e.g. after a restart, since the entry ATR is
    unknown) is closed. Full exits latch (cancel orders, reduce-only close) until flat with
    nothing pending; no entry on that path.
    """

    def __init__(self, config: SSLChannelDualTrancheProfitConfig) -> None:
        super().__init__(config)
        if config.first_tranche_fraction >= 1.0:
            raise ValueError("first_tranche_fraction must be less than 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.initial_stop_atr < 0.01:
            raise ValueError("initial_stop_atr must be at least 0.01")
        required_bars = max(config.ssl_period, config.atr_period)
        required = config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.indicator = SSLChannelState(config.ssl_period, config.atr_period)
        self.position_state: TranchePosition | None = None
        self._entry_quantity = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signal = self._update_indicator(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        orphan = in_position and self.position_state is None
        if self._exit_pending or orphan:
            # A position without tranche state is closed, never held unprotected.
            self._clear_position_state()
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending_orders():
            return
        if self.position_state is not None and not in_position:
            self._clear_position_state()  # entry never filled

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self.position_state is not None:
            action = self.position_state.update(
                high=high,
                low=low,
                close=close,
                initial_stop_atr=float(self.config.initial_stop_atr),
                first_target_atr=float(self.config.first_target_atr),
                trailing_activation_atr=float(self.config.trailing_activation_atr),
                trailing_distance_atr=float(self.config.trailing_distance_atr),
            )
            if action == "EXIT_ALL" or self._is_opposite_signal(signal):
                self._clear_position_state()
                self._latch_exit(True)
                return
            if action == "TAKE_FIRST":
                if not self._take_first_tranche():
                    self.position_state.first_tranche_taken = False
                return

        is_flat = not self.portfolio.is_net_long(self.config.instrument_id) and not self.portfolio.is_net_short(
            self.config.instrument_id
        )
        if is_flat and signal in {"BUY", "SELL"}:
            self._enter(signal, close)

    def _update_indicator(self, bar: Bar) -> str | None:
        return self.indicator.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _is_opposite_signal(self, signal: str | None) -> bool:
        if self.position_state is None:
            return False
        return (self.position_state.side == "LONG" and signal == "SELL") or (
            self.position_state.side == "SHORT" and signal == "BUY"
        )

    def _has_pending(self) -> bool:
        return self._has_pending_orders()

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, signal: str, price: float) -> None:
        quantity = self._position_quantity(price)
        atr = self.indicator.atr
        if quantity is None or atr is None:
            return
        side = OrderSide.BUY if signal == "BUY" else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self._entry_quantity = quantity
        self.position_state = TranchePosition(
            side="LONG" if signal == "BUY" else "SHORT",
            entry_price=price,
            atr_at_entry=atr,
        )

    def _take_first_tranche(self) -> bool:
        if self.instrument is None or self.position_state is None or self._entry_quantity is None:
            return False
        raw_quantity = self._entry_quantity.as_double() * float(self.config.first_tranche_fraction)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            self.log.warning(f"First tranche quantity is below the instrument minimum: {raw_quantity}")
            return False
        side = OrderSide.SELL if self.position_state.side == "LONG" else OrderSide.BUY
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=True,
        )
        self.submit_order(order)
        return True

    def _position_quantity(self, price: float):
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _clear_position_state(self) -> None:
        self.position_state = None
        self._entry_quantity = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.indicator.reset()
        self._clear_position_state()

    def on_reset(self) -> None:
        self.indicator.reset()
        self._clear_position_state()
        self._exit_pending = False
