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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rvi-ema-trend"


class RviEmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rvi_period: PositiveInt = 4
    atr_period: PositiveInt = 19
    fast_ema_period: PositiveInt = 95
    slow_ema_period: PositiveInt = 200
    atr_sl_multiplier: PositiveFloat = 2.0
    atr_tp_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _RviCalculator:
    """Calculate Pine-compatible RVI and its four-point SWMA signal."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._close_open: deque[float] = deque(maxlen=4)
        self._high_low: deque[float] = deque(maxlen=4)
        self._numerators: deque[float] = deque(maxlen=period)
        self._denominators: deque[float] = deque(maxlen=period)
        self._rvi_values: deque[float] = deque(maxlen=4)
        self._previous_rvi: float | None = None
        self._previous_signal: float | None = None

    @staticmethod
    def _swma(values: deque[float]) -> float:
        items = list(values)
        return (items[0] + 2.0 * items[1] + 2.0 * items[2] + items[3]) / 6.0

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float, bool, bool] | None:
        self._close_open.append(close - open_price)
        self._high_low.append(high - low)
        if len(self._close_open) < 4:
            return None

        self._numerators.append(self._swma(self._close_open))
        self._denominators.append(self._swma(self._high_low))
        if len(self._numerators) < self._period:
            return None

        denominator = sum(self._denominators)
        if denominator == 0.0:
            self._previous_rvi = None
            self._previous_signal = None
            self._rvi_values.clear()
            return None

        rvi = sum(self._numerators) / denominator
        self._rvi_values.append(rvi)
        if len(self._rvi_values) < 4:
            return None

        signal = self._swma(self._rvi_values)
        cross_above = (
            self._previous_rvi is not None
            and self._previous_signal is not None
            and self._previous_rvi <= self._previous_signal
            and rvi > signal
        )
        cross_below = (
            self._previous_rvi is not None
            and self._previous_signal is not None
            and self._previous_rvi >= self._previous_signal
            and rvi < signal
        )
        self._previous_rvi = rvi
        self._previous_signal = signal
        return rvi, signal, cross_above, cross_below


class RviEmaTrend(Strategy):
    """Trade RVI crossovers only when price and dual EMAs confirm the trend.

    Each entry freezes its stop and target at the signal bar's low or high plus
    the configured ATR distance. Positions remain open until one level is
    crossed; later RVI signals do not reverse an existing position.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; stop/target checks run before the pending-order
    check, the stop latches reduce-only closes until flat, and a position without levels
    (e.g. after a restart) is closed rather than held.
    """

    def __init__(self, config: RviEmaTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_sl_multiplier < 0.1:
            raise ValueError("atr_sl_multiplier must be >= 0.1")
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self._rvi = _RviCalculator(int(config.rvi_period))
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._stop_price: float | None = None
        self._target_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        signal = self._advance_indicators(bar)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        # Risk exits run before indicator readiness and pending-order checks.
        if self._exit_pending or ((is_long or is_short) and not self._levels_known()):
            self._latch_exit(is_long or is_short)
            return

        if is_long:
            if bar.low.as_double() < self._stop_price:
                self._latch_exit(True)
            elif bar.high.as_double() > self._target_price and not self._has_pending_orders():
                self.close_all_positions(instrument_id, reduce_only=True)
            return

        if is_short:
            if bar.high.as_double() > self._stop_price:
                self._latch_exit(True)
            elif bar.low.as_double() < self._target_price and not self._has_pending_orders():
                self.close_all_positions(instrument_id, reduce_only=True)
            return

        if signal is None or self._has_pending_orders():
            return

        self._stop_price = None
        self._target_price = None
        direction = self._entry_direction(
            cross_above=bool(signal["cross_above"]),
            cross_below=bool(signal["cross_below"]),
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            fast_ema=float(signal["fast_ema"]),
            slow_ema=float(signal["slow_ema"]),
        )
        if direction == 1 and self._enter(OrderSide.BUY, bar.close.as_double()):
            self._stop_price, self._target_price = self._risk_levels(
                direction,
                bar.low.as_double(),
                bar.high.as_double(),
                float(signal["atr"]),
                float(self.config.atr_sl_multiplier),
                float(self.config.atr_tp_multiplier),
            )
        elif direction == -1 and self._enter(OrderSide.SELL, bar.close.as_double()):
            self._stop_price, self._target_price = self._risk_levels(
                direction,
                bar.low.as_double(),
                bar.high.as_double(),
                float(signal["atr"]),
                float(self.config.atr_sl_multiplier),
                float(self.config.atr_tp_multiplier),
            )

    def _advance_indicators(self, bar: Bar) -> dict[str, float | bool] | None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        rvi_result = self._rvi.update(open_price, high, low, close)
        if not (
            rvi_result is not None
            and self._fast_ema.initialized
            and self._slow_ema.initialized
            and self._atr.initialized
        ):
            return None
        _, _, cross_above, cross_below = rvi_result
        return {
            "cross_above": cross_above,
            "cross_below": cross_below,
            "fast_ema": float(self._fast_ema.value),
            "slow_ema": float(self._slow_ema.value),
            "atr": float(self._atr.value),
        }

    @staticmethod
    def _entry_direction(
        *,
        cross_above: bool,
        cross_below: bool,
        low: float,
        high: float,
        fast_ema: float,
        slow_ema: float,
    ) -> int:
        if cross_above and low > fast_ema > slow_ema:
            return 1
        if cross_below and high < fast_ema < slow_ema:
            return -1
        return 0

    @staticmethod
    def _risk_levels(
        direction: int,
        low: float,
        high: float,
        atr: float,
        sl_multiplier: float,
        tp_multiplier: float,
    ) -> tuple[float, float]:
        if direction == 1:
            return low - atr * sl_multiplier, high + atr * tp_multiplier
        return high + atr * sl_multiplier, low - atr * tp_multiplier

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _levels_known(self) -> bool:
        """Levels and a strategy position record exist; anything else is closed."""
        if self._stop_price is None or self._target_price is None:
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
