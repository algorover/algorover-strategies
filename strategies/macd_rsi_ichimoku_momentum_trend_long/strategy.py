from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-ichimoku-momentum-trend-long"


class _Sma:
    """Maintain a fixed-period simple moving average."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class _Ema:
    """Calculate an EMA after seeding it with a period-length SMA."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self._period:
                self.value = sum(self._seed) / self._period
            return self.value
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _Rsi:
    """Calculate Pine-style RSI from Wilder moving averages of price changes."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous is None:
            self._previous = close
            return None
        change = close - self._previous
        self._previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self._period:
                return None
            self._average_gain = sum(self._gains) / self._period
            self._average_loss = sum(self._losses) / self._period
        else:
            self._average_gain = (
                self._average_gain * (self._period - 1) + gain
            ) / self._period
            self._average_loss = (
                self._average_loss * (self._period - 1) + loss
            ) / self._period
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def reset(self) -> None:
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


@dataclass(frozen=True)
class _Signals:
    """Return structure for entry and exit decisions on one closed bar."""

    can_enter: bool
    can_exit: bool


class _SignalState:
    """Reproduce the source SMA Ichimoku, MACD, and RSI bar signals."""

    def __init__(
        self,
        tenkan_length: int,
        kijun_length: int,
        senkou_span_length: int,
        macd_fast_length: int,
        macd_slow_length: int,
        macd_signal_length: int,
        rsi_length: int,
    ) -> None:
        self._tenkan = _Sma(tenkan_length)
        self._kijun = _Sma(kijun_length)
        self._senkou_b = _Sma(senkou_span_length)
        self._span_a_history: deque[float] = deque(maxlen=kijun_length + 1)
        self._macd_fast = _Ema(macd_fast_length)
        self._macd_slow = _Ema(macd_slow_length)
        self._macd_signal = _Ema(macd_signal_length)
        self._rsi = _Rsi(rsi_length)
        self._previous_tenkan: float | None = None
        self._previous_kijun: float | None = None

    def update(self, high: float, low: float, close: float) -> _Signals:
        """Return the two source booleans after consuming one closed bar."""
        high_low = high + low
        tenkan_average = self._tenkan.update(high_low)
        kijun_average = self._kijun.update(high_low)
        senkou_b_average = self._senkou_b.update(high_low)
        tenkan = tenkan_average / 2.0 if tenkan_average is not None else None
        kijun = kijun_average / 2.0 if kijun_average is not None else None
        senkou_b = senkou_b_average / 2.0 if senkou_b_average is not None else None

        if tenkan is not None and kijun is not None:
            self._span_a_history.append((tenkan + kijun) / 2.0)
        senkou_a = (
            self._span_a_history[0]
            if len(self._span_a_history) == self._span_a_history.maxlen
            else None
        )

        fast = self._macd_fast.update(close)
        slow = self._macd_slow.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        signal = self._macd_signal.update(macd) if macd is not None else None
        rsi = self._rsi.update(close)

        crossed_up = bool(
            tenkan is not None
            and kijun is not None
            and self._previous_tenkan is not None
            and self._previous_kijun is not None
            and self._previous_tenkan <= self._previous_kijun
            and tenkan > kijun
        )
        crossed_down = bool(
            tenkan is not None
            and kijun is not None
            and self._previous_tenkan is not None
            and self._previous_kijun is not None
            and self._previous_tenkan >= self._previous_kijun
            and tenkan < kijun
        )
        if tenkan is not None:
            self._previous_tenkan = tenkan
        if kijun is not None:
            self._previous_kijun = kijun

        cloud_entry = bool(
            senkou_a is not None
            and senkou_b is not None
            and macd is not None
            and signal is not None
            and rsi is not None
            and close > senkou_a
            and close > senkou_b
            and macd > signal
            and rsi < 70.0
        )
        cloud_exit = bool(
            senkou_a is not None
            and senkou_b is not None
            and close < senkou_a
            and close < senkou_b
        )
        return _Signals(crossed_up or cloud_entry, crossed_down or cloud_exit)

    def reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._span_a_history.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._rsi.reset()
        self._previous_tenkan = None
        self._previous_kijun = None


class MacdRsiIchimokuMomentumTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_length: PositiveInt = 9
    kijun_length: PositiveInt = 26
    senkou_span_length: PositiveInt = 52
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    buy_sell: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class MacdRsiIchimokuMomentumTrendLong(Strategy):
    """Port FMZ 449971 without altering its closed-bar signal direction.

    Strategy Refactor V3: entries go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction`` 1.0; the 1.0 envelope rejects entries while current equity is
    below initial capital). An entry signal against a short only closes it, as before.
    The source has no loss exit, so ``stop_loss_pct`` closes when a completed bar
    breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat
    with nothing pending.
    """

    def __init__(self, config: MacdRsiIchimokuMomentumTrendLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            int(config.tenkan_length),
            int(config.kijun_length),
            int(config.senkou_span_length),
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
            int(config.rsi_length),
        )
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if signals.can_exit and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals.can_enter and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals.can_enter and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signals.can_exit and self.config.buy_sell and not is_short:
            self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> _Signals:
        return self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
