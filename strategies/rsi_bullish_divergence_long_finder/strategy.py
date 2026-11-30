from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-bullish-divergence-long-finder"


class _PivotDivergenceTracker:
    """RSI pivot divergence state aligned to Pine pivotlow/pivothigh + valuewhen."""

    def __init__(
        self,
        left: int,
        right: int,
        range_lower: int,
        range_upper: int,
        bull_rsi_max: float,
        bear_rsi_min: float,
        bear_rsi_sell_min: float,
    ) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._range_lower = range_lower
        self._range_upper = range_upper
        self._bull_rsi_max = bull_rsi_max
        self._bear_rsi_min = bear_rsi_min
        self._bear_rsi_sell_min = bear_rsi_sell_min
        self._rsi_values: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._highs: deque[float] = deque(maxlen=self._window)
        self._prev_pivot_low_rsi: float | None = None
        self._prev_pivot_low_price: float | None = None
        self._last_pivot_low_price: float | None = None
        self._prev_pivot_high_rsi: float | None = None
        self._prev_pivot_high_price: float | None = None
        self._bars_since_prev_pivot_low = 999
        self._bars_since_prev_pivot_high = 999
        self._rsi_history: deque[float] = deque(maxlen=4)

    def update(
        self,
        rsi: float,
        low: float,
        high: float,
    ) -> tuple[bool, bool, float | None]:
        self._rsi_values.append(rsi)
        self._lows.append(low)
        self._highs.append(high)
        self._rsi_history.append(rsi)
        bull = bear = False
        pivot_low_price: float | None = None

        if len(self._rsi_values) >= self._window:
            center = self._left
            oscs = list(self._rsi_values)
            lows = list(self._lows)
            highs = list(self._highs)
            pivot_low_true = oscs[center] <= min(oscs[:center] + oscs[center + 1 :])
            pivot_high_true = oscs[center] >= max(oscs[:center] + oscs[center + 1 :])

            if pivot_low_true:
                pivot_rsi = oscs[center]
                pivot_low = lows[center]
                pivot_low_price = self._prev_pivot_low_price
                in_range = (
                    self._range_lower <= self._bars_since_prev_pivot_low <= self._range_upper
                )
                rsi_hl = (
                    rsi < self._bull_rsi_max
                    and self._prev_pivot_low_rsi is not None
                    and rsi > self._prev_pivot_low_rsi
                    and in_range
                )
                price_ll = self._prev_pivot_low_price is not None and low < self._prev_pivot_low_price
                bull = price_ll and rsi_hl and pivot_low_true
                if pivot_rsi < self._bull_rsi_max:
                    self._prev_pivot_low_rsi = pivot_rsi
                self._prev_pivot_low_price = pivot_low
                self._last_pivot_low_price = pivot_low
                self._bars_since_prev_pivot_low = 0
            else:
                self._bars_since_prev_pivot_low += 1

            if pivot_high_true:
                pivot_rsi = oscs[center]
                pivot_high = highs[center]
                in_range = (
                    self._range_lower <= self._bars_since_prev_pivot_high <= self._range_upper
                )
                rsi_lh = (
                    self._prev_pivot_high_rsi is not None
                    and rsi < self._prev_pivot_high_rsi
                    and in_range
                )
                price_hh = self._prev_pivot_high_price is not None and high > self._prev_pivot_high_price
                rsi_lag = self._rsi_history[-4] if len(self._rsi_history) >= 4 else 0.0
                bear = (
                    price_hh
                    and rsi_lh
                    and pivot_high_true
                    and pivot_rsi > self._bear_rsi_min
                    and rsi_lag > self._bear_rsi_sell_min
                )
                if pivot_rsi > self._bear_rsi_min:
                    self._prev_pivot_high_rsi = pivot_rsi
                self._prev_pivot_high_price = pivot_high
                self._bars_since_prev_pivot_high = 0
            else:
                self._bars_since_prev_pivot_high += 1

        return bull, bear, pivot_low_price

    def reset(self) -> None:
        self._rsi_values.clear()
        self._lows.clear()
        self._highs.clear()
        self._prev_pivot_low_rsi = None
        self._prev_pivot_low_price = None
        self._last_pivot_low_price = None
        self._prev_pivot_high_rsi = None
        self._prev_pivot_high_price = None
        self._bars_since_prev_pivot_low = 999
        self._bars_since_prev_pivot_high = 999
        self._rsi_history.clear()


class RsiBullishDivergenceLongFinderConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hourly_bar_type: BarType
    rsi_period: PositiveInt = 14
    pivot_left: PositiveInt = 25
    pivot_right: PositiveInt = 5
    range_lower: PositiveInt = 5
    range_upper: PositiveInt = 50
    bull_rsi_max: PositiveFloat = 40.0
    bear_rsi_min: PositiveFloat = 50.0
    bear_rsi_sell_min: PositiveFloat = 60.0
    hourly_rsi_max: PositiveFloat = 40.0
    sell_rsi_level: PositiveFloat = 75.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiBullishDivergenceLongFinder(Strategy):
    """RSI bullish divergence long with hourly RSI filter and bracket exits.

    FMZ index 4911 (Bullish-Divergence-Short-term-Long-Trade-Finder-Strategy.md).
    Long on RSI pivot bullish divergence when close is below the prior pivot low
    and hourly RSI < 40; exit on 5% stop, RSI > 75, or bearish divergence. Nautilus
    RSI scaled to 0–100. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``;
    ``request.security(..., '60', ...)`` → hourly bar subscription.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source close-based percent stop from the actual average
    entry is kept, now checked on every signal bar (also after a restart) and latched until
    flat with nothing pending; a net position without a strategy position record is closed.
    RSI and bearish-divergence closes are unchanged.
    """

    def __init__(self, config: RsiBullishDivergenceLongFinderConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.hourly_bar_type = config.hourly_bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._hourly_rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._tracker = _PivotDivergenceTracker(
            int(config.pivot_left),
            int(config.pivot_right),
            int(config.range_lower),
            int(config.range_upper),
            float(config.bull_rsi_max),
            float(config.bear_rsi_min),
            float(config.bear_rsi_sell_min),
        )
        self._hourly_rsi_value = 100.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.hourly_bar_type):
            self.request_bars(bar_type, start=warmup_start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.hourly_bar_type:
                self._update_hourly(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.hourly_bar_type:
            self._update_hourly(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(close)
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if state is None or self._has_pending():
            return

        if not is_long and state["long_entry"]:
            self._enter(close)
            return

        if not is_long:
            return

        if self._should_exit(state["rsi"], state["bear"]):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _update_hourly(self, bar: Bar) -> None:
        self._hourly_rsi.update_raw(bar.close.as_double())
        if self._hourly_rsi.initialized:
            self._hourly_rsi_value = float(self._hourly_rsi.value) * 100.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return None

        rsi = float(self._rsi.value) * 100.0
        bull, bear, prev_pivot_low = self._tracker.update(rsi, low, high)
        long_entry = False
        if trade and bull and prev_pivot_low is not None:
            long_entry = close < prev_pivot_low and self._hourly_rsi_value < float(
                self.config.hourly_rsi_max,
            )
        if not trade:
            return None
        return {"rsi": rsi, "bear": bear, "long_entry": long_entry}

    def _should_exit(self, rsi: float, bear: bool) -> bool:
        return rsi > float(self.config.sell_rsi_level) or bear

    def _risk_exit_hit(self, close: float) -> bool:
        """Source stop: completed-bar close below the actual average entry by stop_loss_pct."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        avg = float(positions[0].avg_px_open)
        if avg <= 0.0:
            return True
        return close * 100.0 < avg * (100.0 - float(self.config.stop_loss_pct))

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        self.unsubscribe_bars(self.hourly_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._hourly_rsi.reset()
        self._tracker.reset()
        self._hourly_rsi_value = 100.0
        self._exit_pending = False
