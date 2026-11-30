from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-crossover"


def _cross_signal(
    previous_short: float,
    previous_medium: float,
    current_short: float,
    current_medium: float,
    current_long: float,
) -> tuple[bool, bool]:
    """Return the FMZ long and short crossover signals in that order."""
    crossed_above = previous_short <= previous_medium and current_short > current_medium
    crossed_below = previous_short >= previous_medium and current_short < current_medium
    return (
        crossed_above and current_medium > current_long,
        crossed_below and current_medium < current_long,
    )


class TripleEmaCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 9
    medium_ema_length: PositiveInt = 21
    long_ema_length: PositiveInt = 55
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    risk_reward_ratio: PositiveFloat = 1.2
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TripleEmaCrossover(Strategy):
    """Trade triple-EMA crossovers with ATR stop and reward-based target exits.

    The source uses 1-hour close bars. A long signal requires EMA(9) to cross
    above EMA(21) while EMA(21) is above EMA(55); the short side is symmetric.
    Stop and target prices are frozen from the signal-bar close and ATR value.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.1 maps to ``leverage x order_fraction``).
    The source ATR stop frozen at entry is kept as the loss exit: a completed bar through it
    cancels open orders and latches reduce-only closes until flat with nothing pending. A
    position without a recorded stop (e.g. after a restart) is closed the same way because
    the ATR distance is not a fixed preset. The reward target closes reduce-only. Entries
    open only when flat (no reversal).
    """

    def __init__(self, config: TripleEmaCrossoverConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not (
            int(config.short_ema_length)
            < int(config.medium_ema_length)
            < int(config.long_ema_length)
        ):
            raise ValueError("EMA lengths must be strictly increasing")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._medium_ema = ExponentialMovingAverage(int(config.medium_ema_length))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_length))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._previous_short: float | None = None
        self._previous_medium: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return

        instrument_id = self.config.instrument_id
        signal = self._update_indicators(bar)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._clear_exit()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if in_position and self._target_hit(high, low, is_long=is_long):
            self.close_all_positions(instrument_id, reduce_only=True)
            self._clear_exit()
            return

        if signal is None or is_long or is_short or self._has_pending():
            return

        long_signal, short_signal, atr = signal
        close = bar.close.as_double()
        if long_signal:
            self._enter(OrderSide.BUY, close, atr)
        elif short_signal:
            self._enter(OrderSide.SELL, close, atr)

    def _update_indicators(self, bar: Bar) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._short_ema.update_raw(close)
        self._medium_ema.update_raw(close)
        self._long_ema.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)

        if not (
            self._short_ema.initialized
            and self._medium_ema.initialized
            and self._long_ema.initialized
            and self._atr.initialized
        ):
            return None

        current_short = float(self._short_ema.value)
        current_medium = float(self._medium_ema.value)
        current_long = float(self._long_ema.value)
        signal = None
        if self._previous_short is not None and self._previous_medium is not None:
            long_signal, short_signal = _cross_signal(
                self._previous_short,
                self._previous_medium,
                current_short,
                current_medium,
                current_long,
            )
            signal = (long_signal, short_signal, float(self._atr.value))
        self._previous_short = current_short
        self._previous_medium = current_medium
        return signal

    def _arm_exit(self, close: float, atr: float, *, is_long: bool) -> None:
        risk = atr * float(self.config.atr_multiplier)
        reward = risk * float(self.config.risk_reward_ratio)
        if is_long:
            self._stop_price = close - risk
            self._target_price = close + reward
        else:
            self._stop_price = close + risk
            self._target_price = close - reward

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR stop; a position without a recorded stop is closed."""
        if self._stop_price is None:
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _target_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._target_price is None:
            return False
        if is_long:
            return high >= self._target_price
        return low <= self._target_price

    def _clear_exit(self) -> None:
        self._stop_price = None
        self._target_price = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float, atr: float) -> bool:
        quantity = self._order_quantity(price)
        if quantity is None:
            return False
        self._arm_exit(price, atr, is_long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _order_quantity(self, price: float):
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
