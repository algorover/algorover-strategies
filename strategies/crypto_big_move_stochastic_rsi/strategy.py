from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CryptoBigMoveStochasticRsiStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the big-move Stochastic RSI reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    lookback_period: PositiveInt = 24
    big_move_threshold_pct: PositiveFloat = 2.5
    rsi_length: PositiveInt = 14
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 3
    d_smoothing: PositiveInt = 3
    oversold_threshold: PositiveFloat = 3.0
    overbought_threshold: PositiveFloat = 97.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.33
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 2


class _RollingSma:
    """Maintain a rolling arithmetic mean with Pine-compatible readiness."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.values: deque[float] = deque()
        self.total = 0.0

    def update(self, value: float) -> float | None:
        self.values.append(value)
        self.total += value
        if len(self.values) > self.period:
            self.total -= self.values.popleft()
        if len(self.values) < self.period:
            return None
        return self.total / self.period

    def reset(self) -> None:
        self.values.clear()
        self.total = 0.0


class _PineRsi:
    """Calculate RSI using Pine's Wilder moving-average initialization."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.seed_gains: list[float] = []
        self.seed_losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None

        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)

        if self.average_gain is None or self.average_loss is None:
            self.seed_gains.append(gain)
            self.seed_losses.append(loss)
            if len(self.seed_gains) < self.period:
                return None
            self.average_gain = sum(self.seed_gains) / self.period
            self.average_loss = sum(self.seed_losses) / self.period
        else:
            self.average_gain = ((self.period - 1) * self.average_gain + gain) / self.period
            self.average_loss = ((self.period - 1) * self.average_loss + loss) / self.period

        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 0.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self.previous_close = None
        self.seed_gains.clear()
        self.seed_losses.clear()
        self.average_gain = None
        self.average_loss = None


class _StochasticRsi:
    """Calculate Pine Stochastic RSI and its two simple moving averages."""

    def __init__(self, stochastic_length: int, k_smoothing: int, d_smoothing: int) -> None:
        self.rsi_values: deque[float] = deque(maxlen=stochastic_length)
        self.k_average = _RollingSma(k_smoothing)
        self.d_average = _RollingSma(d_smoothing)

    def update(self, rsi: float) -> tuple[float | None, float | None]:
        """Return the current smoothed K and D values, or None until ready."""
        self.rsi_values.append(rsi)
        if len(self.rsi_values) < self.rsi_values.maxlen:
            return None, None

        highest = max(self.rsi_values)
        lowest = min(self.rsi_values)
        raw_value = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        current_k = self.k_average.update(raw_value)
        if current_k is None:
            return None, None
        return current_k, self.d_average.update(current_k)

    def reset(self) -> None:
        self.rsi_values.clear()
        self.k_average.reset()
        self.d_average.reset()


class CryptoBigMoveStochasticRsiStrategy(Strategy):
    """Enter or reverse after a large close move at an extreme Stochastic RSI."""

    def __init__(self, config: CryptoBigMoveStochasticRsiStrategyConfig) -> None:
        super().__init__(config)
        if config.oversold_threshold >= config.overbought_threshold:
            raise ValueError("oversold_threshold must be less than overbought_threshold")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds the exposure envelope")
        self._held_bars = 0

        self.instrument: Instrument | None = None
        self.closes: deque[float] = deque(maxlen=config.lookback_period)
        self.rsi = _PineRsi(config.rsi_length)
        self.stochastic_rsi = _StochasticRsi(
            config.stochastic_length,
            config.k_smoothing,
            config.d_smoothing,
        )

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
            self._update_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar.close.as_double())
        if self._holding_limit_reached():
            return
        current_direction = self._current_direction()
        if signal == 0 or signal == current_direction:
            return
        if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
            return

        self._submit_target_order(signal, bar.close.as_double())

    def _update_signal(self, close: float) -> int:
        """Update source calculations and return the entry direction as -1, 0, or 1."""
        self.closes.append(close)
        percent_change: float | None = None
        if len(self.closes) == self.config.lookback_period:
            source_close = self.closes[0]
            percent_change = abs(close - source_close) / source_close

        rsi_value = self.rsi.update(close)
        current_k: float | None = None
        current_d: float | None = None
        if rsi_value is not None:
            current_k, current_d = self.stochastic_rsi.update(rsi_value)

        return self._signal_direction(
            percent_change=percent_change,
            current_k=current_k,
            current_d=current_d,
            big_move_threshold_pct=self.config.big_move_threshold_pct,
            oversold_threshold=self.config.oversold_threshold,
            overbought_threshold=self.config.overbought_threshold,
        )

    @staticmethod
    def _signal_direction(
        *,
        percent_change: float | None,
        current_k: float | None,
        current_d: float | None,
        big_move_threshold_pct: float,
        oversold_threshold: float,
        overbought_threshold: float,
    ) -> int:
        """Return the FMZ entry direction while preserving inclusive move checks."""
        if percent_change is None or current_k is None or current_d is None:
            return 0
        if percent_change < big_move_threshold_pct / 100.0:
            return 0
        if current_k < oversold_threshold or current_d < oversold_threshold:
            return 1
        if current_k > overbought_threshold or current_d > overbought_threshold:
            return -1
        return 0

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _submit_target_order(self, signal: int, close: float) -> None:
        """Reach the managed target by closing only the actual opposite quantity."""
        assert self.instrument is not None
        if (self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
                or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)):
            return
        current_direction = self._current_direction()
        if signal == current_direction:
            return
        closing_quantity = sum(float(position.quantity) for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )) if current_direction else 0.0
        quantity = self._qty(close, closing_quantity=closing_quantity)
        if quantity is None:
            return

        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float, *, closing_quantity: float = 0.0):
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
            target_quantity = float(quantity)
            if closing_quantity:
                quantity = round_order_quantity(
                    raw_quantity=target_quantity + closing_quantity,
                    rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
                )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="crypto-big-move-stochastic-rsi", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crypto-big-move-stochastic-rsi", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": float(quantity) * price * float(self.instrument.multiplier),
                     "target_actual_notional": minimums.actual_notional,
                     "target_quantity": target_quantity, "closing_quantity": closing_quantity,
                     "submitted_notional": float(quantity) * price * float(self.instrument.multiplier)},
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self.closes.clear()
        self.rsi.reset()
        self.stochastic_rsi.reset()
