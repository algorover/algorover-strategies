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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


STRATEGY_SLUG = "ema-rsi-momentum-cross-persist"


class EmaRsiMomentumCrossPersistConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 5
    ema_mid_length: PositiveInt = 13
    ema_slow_length: PositiveInt = 40
    ema_trend_length: PositiveInt = 55
    rsi_length: PositiveInt = 14
    rsi_avg_length: PositiveInt = 14
    distance_window: PositiveInt = 5
    rsi_strong_buy: PositiveFloat = 60.0
    rsi_strong_sell: PositiveFloat = 40.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiMomentumCrossPersist(Strategy):
    """EMA stack with RSI average, distance persistence, and stance entries.

    FMZ index 3896 — Multi-Indicator-Dynamic-Momentum-Cross-Strategy.md. Maintains a
    persisted ``lastSignal`` state from EMA5/13/40/55 alignment, RSI versus its SMA,
    and expanding EMA40-EMA13 distance. Enters long when ``lastSignal == long`` and
    short when ``lastSignal == short``. Green/red RSI states are display-only. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite stance closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaRsiMomentumCrossPersistConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema5 = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema13 = ExponentialMovingAverage(int(config.ema_mid_length))
        self._ema40 = ExponentialMovingAverage(int(config.ema_slow_length))
        self._ema55 = ExponentialMovingAverage(int(config.ema_trend_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._rsi_avg = _RollingSma(int(config.rsi_avg_length))
        window = int(config.distance_window)
        self._distances: deque[float] = deque(maxlen=window)
        self._distances_40_13: deque[float] = deque(maxlen=window)
        self._prev_distance_40_13: float | None = None
        self._last_signal: str = "neutral"
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signal = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signal == "long" and not is_long:
            side = OrderSide.BUY
        elif signal == "short" and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> str | None:
        close = bar.close.as_double()
        self._ema5.update_raw(close)
        self._ema13.update_raw(close)
        self._ema40.update_raw(close)
        self._ema55.update_raw(close)
        self._rsi.update_raw(close)

        if not all(
            x.initialized
            for x in (self._ema5, self._ema13, self._ema40, self._ema55, self._rsi)
        ):
            return None

        ema5 = float(self._ema5.value)
        ema13 = float(self._ema13.value)
        ema40 = float(self._ema40.value)
        ema55 = float(self._ema55.value)
        rsi_val = float(self._rsi.value) * 100.0
        avg_rsi = self._rsi_avg.update(rsi_val)
        if avg_rsi is None:
            return None

        distance = abs(ema5 - ema13)
        self._distances.append(distance)
        if len(self._distances) < int(self.config.distance_window):
            return None
        avg_distance = sum(self._distances) / len(self._distances)

        distance_40_13 = abs(ema40 - ema13)
        self._distances_40_13.append(distance_40_13)

        ema_short_term = ema5 > ema13
        ema_long_term = ema40 > ema55
        rsi_condition = rsi_val > 50.0 and rsi_val > avg_rsi
        neutral_condition = distance < avg_distance or ema13 > ema5
        short_condition = ema40 > ema55
        long_condition = ema_short_term and ema_long_term and rsi_condition and not neutral_condition
        green_condition = rsi_val > float(self.config.rsi_strong_buy)
        red_condition = rsi_val < float(self.config.rsi_strong_sell)
        distance_condition = (
            self._prev_distance_40_13 is None or distance_40_13 > self._prev_distance_40_13
        )

        if close > ema5:
            if long_condition and distance_condition:
                self._last_signal = "long"
            elif short_condition and distance_condition:
                self._last_signal = "short"
            elif neutral_condition:
                self._last_signal = "neutral"
            elif green_condition:
                self._last_signal = "green"
            elif red_condition:
                self._last_signal = "red"
        else:
            if long_condition:
                self._last_signal = "long"
            elif short_condition:
                self._last_signal = "short"
            elif green_condition:
                self._last_signal = "green"
            elif red_condition:
                self._last_signal = "red"
            else:
                self._last_signal = "neutral"

        self._prev_distance_40_13 = distance_40_13
        if not trade:
            return None
        if self._last_signal == "long":
            return "long"
        if self._last_signal == "short":
            return "short"
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema5.reset()
        self._ema13.reset()
        self._ema40.reset()
        self._ema55.reset()
        self._rsi.reset()
        self._rsi_avg.reset()
        self._distances.clear()
        self._distances_40_13.clear()
        self._prev_distance_40_13 = None
        self._last_signal = "neutral"
        self._exit_pending = False
        self._deferred_entry = None
