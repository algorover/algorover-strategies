from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Reversal123State:
    """Maintain the sticky Pine Reversal123 state between qualifying turns."""

    def __init__(self, level: float) -> None:
        self.level = level
        self.closes: deque[float] = deque(maxlen=3)
        self.position = 0

    def update(self, close: float, fast: float | None, slow: float | None) -> int:
        self.closes.append(close)
        if len(self.closes) < 3 or fast is None or slow is None:
            return self.position

        current, previous, older = self.closes[-1], self.closes[-2], self.closes[-3]
        if older < previous and current > previous and fast < slow and fast > self.level:
            self.position = 1
        elif older > previous and current < previous and fast > slow and fast < self.level:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self.closes.clear()
        self.position = 0


class _DpoState:
    """Maintain the sticky sign of close minus its simple moving average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.closes: deque[float] = deque(maxlen=length)
        self.position = 0
        self.initialized = False

    def update(self, close: float) -> int:
        self.closes.append(close)
        if len(self.closes) < self.length:
            return self.position

        self.initialized = True
        difference = close - (sum(self.closes) / self.length)
        if difference > 0.0:
            self.position = 1
        elif difference < 0.0:
            self.position = -1
        return self.position

    def reset(self) -> None:
        self.closes.clear()
        self.position = 0
        self.initialized = False


class CycleReversalTrendFollowingAfterPullbackConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 1
    stoch_d_length: PositiveInt = 3
    stoch_level: PositiveFloat = 50.0
    dpo_length: PositiveInt = 14
    reverse: bool = False
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 1


class CycleReversalTrendFollowingAfterPullback(Strategy):
    """FMZ 432231 agreement strategy combining Reversal123 and DPO states.

    Both component states persist independently, while disagreement produces a
    neutral combined signal and closes any open position. Opposite agreement
    closes the current position before entering the other side. The source has
    no stop-loss or take-profit rules.
    """

    def __init__(self, config: CycleReversalTrendFollowingAfterPullbackConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.stoch_d_length),
            int(config.stoch_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._reversal = _Reversal123State(float(config.stoch_level))
        self._dpo = _DpoState(int(config.dpo_length))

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        ready = self._advance(bar)
        if self._holding_limit_reached():
            return
        if not ready or self._has_pending_orders():
            return

        signal = self._combined_signal()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._enter(side, bar.close.as_double())

    def _advance(self, bar: Bar) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._stoch.update_raw(high, low, close)
        self._dpo.update(close)
        stochastic_ready = self._stoch.initialized
        self._reversal.update(
            close,
            self._stoch.value_k if stochastic_ready else None,
            self._stoch.value_d if stochastic_ready else None,
        )
        return stochastic_ready and self._dpo.initialized

    def _combined_signal(self) -> int:
        signal = 0
        if self._reversal.position == 1 and self._dpo.position == 1:
            signal = 1
        elif self._reversal.position == -1 and self._dpo.position == -1:
            signal = -1
        return -signal if self.config.reverse else signal

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
                strategy_slug="cycle-reversal-trend-following-after-pullback", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="cycle-reversal-trend-following-after-pullback", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._stoch.reset()
        self._reversal.reset()
        self._dpo.reset()
