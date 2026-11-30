from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "simple-ema20-strategy-stochastic"


class SimpleEma20StochasticConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the representable numeric FMZ defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    period_k: PositiveInt = 14
    smooth_k: PositiveInt = 1
    period_d: PositiveInt = 3
    ema_period: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.001
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0013


class SimpleEma20Stochastic(Strategy):
    """Long-only EMA trend strategy confirmed by a stochastic oscillator.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the former fixed 100 USDT order_cash maps to
    ``order_fraction`` 0.001 of 100000 initial capital at leverage 1). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar's low breaches the percentage below the actual average entry price (rebuilt from
    the cache after a restart), then latches (cancel open orders, keep closing) until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: SimpleEma20StochasticConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._ema: float | None = None
        self._ema_values: deque[float] = deque(maxlen=config.ema_period + 1)
        self._highs: deque[float] = deque(maxlen=config.period_k)
        self._lows: deque[float] = deque(maxlen=config.period_k)
        self._closes: deque[float] = deque(maxlen=config.period_k)
        self._raw_stoch_values: deque[float] = deque(maxlen=config.smooth_k)
        self._k_values: deque[float] = deque(maxlen=config.period_d)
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
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, trade: bool) -> None:
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_indicators(
            high=bar.high.as_double(),
            low=low,
            close=close,
        )
        if not trade:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and (not is_long or self._stop_hit(low))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        action = self._current_action(low=low, close=close)
        self._apply_action(action, close, is_long=is_long)

    def _update_indicators(self, *, high: float, low: float, close: float) -> None:
        alpha = 2.0 / (self.config.ema_period + 1.0)
        self._ema = close if self._ema is None else alpha * close + (1.0 - alpha) * self._ema
        self._ema_values.append(self._ema)

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < self.config.period_k:
            return

        lowest = min(self._lows)
        highest = max(self._highs)
        raw_k = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_stoch_values.append(raw_k)
        if len(self._raw_stoch_values) == self.config.smooth_k:
            self._k_values.append(sum(self._raw_stoch_values) / self.config.smooth_k)

    def _current_action(self, *, low: float, close: float) -> int:
        """Return 1 to enter long, -1 to close long, or 0 to hold."""
        if self._ema is None or len(self._ema_values) <= self.config.ema_period:
            return 0
        if len(self._k_values) < self.config.period_d:
            return 0
        current_k = self._k_values[-1]
        current_d = sum(self._k_values) / self.config.period_d
        ema_lag = self._ema_values[0]
        return self._signal_action(
            low=low,
            close=close,
            ema=self._ema,
            ema_lag=ema_lag,
            k=current_k,
            d=current_d,
        )

    @staticmethod
    def _signal_action(
        *,
        low: float,
        close: float,
        ema: float,
        ema_lag: float,
        k: float,
        d: float,
    ) -> int:
        """Evaluate the FMZ entry before its independent close condition."""
        if close < ema:
            return -1
        if low > ema and k > d and ema > ema_lag:
            return 1
        return 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _apply_action(self, action: int, price: float, *, is_long: bool) -> None:
        if action < 0:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action <= 0 or is_long:
            return
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )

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

    def _stop_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema = None
        self._ema_values.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raw_stoch_values.clear()
        self._k_values.clear()
        self._exit_pending = False
