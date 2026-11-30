from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-cross"


class StochCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Stochastic %K/%D cross entries with recent-extreme stop and percent TP."""

    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 13
    period_d: PositiveInt = 3
    slowing: PositiveInt = 4
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    stop_lookback_bars: PositiveInt = 5
    take_profit_pct: PositiveFloat = 3.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class StochCross(Strategy):
    """Port of FMZ STOCH auto-trading: K/D crosses with zone filters.

    Long when %K crosses above %D while %K < overbought; short on the opposite
    cross while %K > oversold. Stop uses the recent lookback extreme; take
    profit uses a percentage of entry (replacing Pine mintick profit points).

    2026-08-11: fixed ``Stochastics`` defaulting to EMA slowing and a
    "ratio" %D formula, neither of which match Pine's ``sma(stoch(...),
    smoothK)`` / ``sma(k, periodD)``; now passes
    ``ma_type=MovingAverageType.SIMPLE, d_method="moving_average"``. Also
    worth noting: the source's 50%-partial-profit exit is not implemented,
    and reverse signals close the position rather than flip it same-bar
    (both are the same simplification used across this batch of ported
    strategies).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source lookback-extreme stop now cancels open orders and latches reduce-only closes
    until flat with nothing pending; an open position without a recorded stop or strategy
    position record (for example after a restart) is closed the same way.
    """

    def __init__(self, config: StochCrossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.stoch = Stochastics(
            config.period_k,
            config.period_d,
            config.slowing,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._highs: deque[float] = deque(maxlen=config.stop_lookback_bars)
        self._lows: deque[float] = deque(maxlen=config.stop_lookback_bars)
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._entry = 0.0
        self._stop_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_k, prev_d = self._prev_k, self._prev_d
        self._update(bar)
        if prev_k is None or prev_d is None or not self.stoch.initialized:
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._entry = self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        k, d = self.stoch.value_k, self.stoch.value_d
        cross_up = prev_k <= prev_d and k > d
        cross_dn = prev_k >= prev_d and k < d

        if in_position:
            entry = self._average_entry() or self._entry
            if is_long:
                tp_hit = close >= entry * (1.0 + float(self.config.take_profit_pct) / 100.0)
            else:
                tp_hit = close <= entry * (1.0 - float(self.config.take_profit_pct) / 100.0)
            if tp_hit or (is_long and cross_dn) or (is_short and cross_up):
                # Keep the recorded stop until the close fills; the next entry replaces it.
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self.config.allow_long and cross_up and k < float(self.config.overbought):
            stop = min(self._lows) if self._lows else bar.low.as_double()
            self._enter(OrderSide.BUY, close, stop)
        elif self.config.allow_short and cross_dn and k > float(self.config.oversold):
            stop = max(self._highs) if self._highs else bar.high.as_double()
            self._enter(OrderSide.SELL, close, stop)

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Source lookback-extreme stop on the completed close; restart-safe fallback."""
        if self._stop_price <= 0.0 or self._average_entry() is None:
            # No recorded stop or no strategy position record: exit rather than hold unprotected.
            return True
        if is_long:
            return close <= self._stop_price
        return close >= self._stop_price

    def _update(self, bar: Bar) -> None:
        if self.stoch.initialized:
            self._prev_k, self._prev_d = self.stoch.value_k, self.stoch.value_d
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.stoch.update_raw(high, low, close)
        self._highs.append(high)
        self._lows.append(low)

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        self._entry = price
        self._stop_price = stop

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.stoch.reset()
        self._highs.clear()
        self._lows.clear()
        self._prev_k = self._prev_d = None
        self._entry = self._stop_price = 0.0
        self._exit_pending = False
