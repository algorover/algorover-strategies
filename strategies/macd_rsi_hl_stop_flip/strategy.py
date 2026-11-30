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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "macd-rsi-hl-stop-flip"


class _PineEma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._alpha = 2.0 / (length + 1.0)

    def update(self, src: float) -> float:
        if self.value is None:
            self.value = src
        else:
            self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    @property
    def initialized(self) -> bool:
        return self.value is not None


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.avg_gain = 0.0
        self.avg_loss = 0.0
        self.value = 50.0
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self.initialized = False

    def update(self, close: float) -> float:
        if self.previous is None:
            self.previous = close
            return self.value
        change = close - self.previous
        self.previous = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if not self.initialized:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                return self.value
            self.avg_gain = sum(self._seed_gains) / self.period
            self.avg_loss = sum(self._seed_losses) / self.period
            self.initialized = True
        else:
            self.avg_gain = ((self.period - 1) * self.avg_gain + gain) / self.period
            self.avg_loss = ((self.period - 1) * self.avg_loss + loss) / self.period
        if self.avg_loss == 0.0:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self.avg_gain / self.avg_loss)
        return self.value


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MacdRsiHlStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 12
    slow_length: PositiveInt = 26
    signal_length: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 0.01
    entry_stop_loss_pct: PositiveFloat = 10.0
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    stop_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdRsiHlStopFlip(Strategy):
    """MACD crossover with RSI momentum filter and rolling high/low stops.

    FMZ index 5426 (Trend-Following-Trading-Strategy-with-Momentum-Filtering.md).
    Long on ``crossover(macd, signal)`` with ``rsi > threshold``; short on
    ``crossunder`` with ``rsi < threshold``. Stops at prior bar rolling
    ``highest/lowest(close, 10)`` scaled by ``stop_loss_pct``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-21: initial port.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The rolling
    close stop is re-anchored every bar, so ``entry_stop_loss_pct`` adds a stop from the
    actual average entry (also after a restart); a net position without a strategy
    position record is closed. Stop exits latch until flat with nothing pending.
    """

    def __init__(self, config: MacdRsiHlStopFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1")
        if not 0.1 <= config.entry_stop_loss_pct < 100:
            raise ValueError("entry_stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _PineEma(int(config.fast_length))
        self._slow = _PineEma(int(config.slow_length))
        self._signal = _PineEma(int(config.signal_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._closes: deque[float] = deque(maxlen=int(config.stop_lookback) + 2)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._deferred_stop = 0.0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if risk_hit:
            self._stop_price = 0.0
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        bullish, bearish, long_stop, short_stop = signals
        close = bar.close.as_double()

        if bullish and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close, long_stop)
            else:
                self._open(OrderSide.BUY, close, long_stop)
        elif bearish and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close, short_stop)
            else:
                self._open(OrderSide.SELL, close, short_stop)
        elif is_long and long_stop > 0.0:
            self._stop_price = long_stop
        elif is_short and short_stop > 0.0:
            self._stop_price = short_stop

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price > 0.0:
            if is_long and low <= self._stop_price:
                return True
            if not is_long and high >= self._stop_price:
                return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.entry_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _open(self, side: OrderSide, close: float, stop: float) -> None:
        if self._enter(side, close):
            self._stop_price = stop

    def _flip(self, side: OrderSide, price: float, stop: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self._deferred_stop = stop
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._stop_price = 0.0
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, self._deferred_stop)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        macd = fast - slow
        signal = self._signal.update(macd)
        rsi = self._rsi.update(close)
        self._closes.append(close)

        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd
        self._prev_signal = signal

        lookback = int(self.config.stop_lookback)
        long_stop = 0.0
        short_stop = 0.0
        if len(self._closes) > lookback:
            window = list(self._closes)[-(lookback + 1) : -1]
            if window:
                long_stop = max(window) * (1.0 - float(self.config.stop_loss_pct))
                short_stop = min(window) * (1.0 + float(self.config.stop_loss_pct))

        if (
            not trade
            or prev_macd is None
            or prev_signal is None
            or not self._rsi.initialized
        ):
            return None

        bullish = _crossed_over(prev_macd, prev_signal, macd, signal) and rsi > float(
            self.config.rsi_threshold,
        )
        bearish = _crossed_under(prev_macd, prev_signal, macd, signal) and rsi < float(
            self.config.rsi_threshold,
        )
        return bullish, bearish, long_stop, short_stop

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self._closes.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
