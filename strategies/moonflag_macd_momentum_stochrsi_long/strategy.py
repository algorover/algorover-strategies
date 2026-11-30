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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moonflag-macd-momentum-stochrsi-long"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class PineWma:
    """Pine ``ta.wma`` on a scalar stream."""

    def __init__(self, period: int) -> None:
        self.period = max(1, period)
        self._window: deque[float] = deque(maxlen=self.period)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._window.append(src)
        if len(self._window) < self.period:
            return None
        weights = range(1, self.period + 1)
        total_w = sum(weights)
        self.value = sum(w * v for w, v in zip(weights, self._window, strict=True)) / total_w
        return self.value

    def reset(self) -> None:
        self._window.clear()
        self.value = None


class MoonFlagLayer:
  """One ``d(gaps, data)`` triple-WMA stage from Pine."""

  def __init__(self, gaps: int) -> None:
      third = round(gaps / 3)
      half = round((gaps - third) / 2)
      tail = int((gaps - third) / 2)
      self._w1 = PineWma(half)
      self._w2 = PineWma(third)
      self._w3 = PineWma(tail)

  def update(self, src: float) -> float | None:
      v1 = self._w1.update(src)
      if v1 is None:
          return None
      v2 = self._w2.update(v1)
      if v2 is None:
          return None
      return self._w3.update(v2)

  def reset(self) -> None:
      self._w1.reset()
      self._w2.reset()
      self._w3.reset()


class MoonFlagAverage:
    """Pine ``MoonFlagAverage(gaps, data)``."""

    def __init__(self, gaps: int) -> None:
        self._layers = [MoonFlagLayer(gaps) for _ in range(3)]

    def update(self, src: float) -> float | None:
        value = src
        for layer in self._layers:
            value = layer.update(value)
            if value is None:
                return None
        return value

    def reset(self) -> None:
        for layer in self._layers:
            layer.reset()


class PineRsi:
    """Pine ``ta.rsi`` on 0–100 scale."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed_up: deque[float] = deque(maxlen=period)
        self._seed_down: deque[float] = deque(maxlen=period)
        self._up_rma: float | None = None
        self._down_rma: float | None = None
        self.value: float | None = None
        self._prev_close: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        up = max(change, 0.0)
        down = max(-change, 0.0)
        if self._up_rma is None:
            self._seed_up.append(up)
            self._seed_down.append(down)
            if len(self._seed_up) >= self.period:
                self._up_rma = sum(self._seed_up) / self.period
                self._down_rma = sum(self._seed_down) / self.period
        else:
            self._up_rma = (self._up_rma * (self.period - 1) + up) / self.period
            self._down_rma = (self._down_rma * (self.period - 1) + down) / self.period
        if self._up_rma is None or self._down_rma is None:
            return None
        if self._down_rma == 0.0:
            self.value = 100.0
        elif self._up_rma == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up_rma / self._down_rma))
        return self.value


class MoonflagMacdMomentumStochrsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    macd_fast: PositiveInt = 50
    macd_slow: PositiveInt = 200
    macd_signal: PositiveInt = 9
    momentum_fast: PositiveInt = 12
    momentum_signal: PositiveInt = 20
    rsi_length: PositiveInt = 7
    stoch_length: PositiveInt = 8
    stoch_k_smooth: PositiveInt = 2
    stoch_d_smooth: PositiveInt = 3
    stoch_exit_level: PositiveFloat = 20.0
    use_stoch_exit: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MoonflagMacdMomentumStochrsiLong(Strategy):
    """MoonFlag MACD momentum StochRSI daily long with close-only exit.

    FMZ index 4751. Long when ``MACDdelta > 0``, ``uptrend > 1``, and MoonFlag
    momentum line is positive; ``strategy.close`` when MACD/momentum turn down,
    ``downtrend < 1``, and StochRSI exceeds 20 (short branch disabled). Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``yearin`` filter omitted for rolling
    backtests.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the Pine 80%
    equity sizing, previously a 0.30 account-balance notional fraction). The source has
    no loss exit, so ``stop_loss_pct`` closes when a completed bar low breaches that
    distance below the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MoonflagMacdMomentumStochrsiLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = SimpleMovingAverage(int(config.macd_signal))
        momentum_fast = int(config.momentum_fast)
        momentum_slow = momentum_fast * 2
        self._moon_fast = MoonFlagAverage(momentum_fast)
        self._moon_slow = MoonFlagAverage(momentum_slow)
        self._moon_signal = MoonFlagAverage(int(config.momentum_signal))
        self._rsi = PineRsi(int(config.rsi_length))
        self._rsi_hist: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_hist: deque[float] = deque(maxlen=int(config.stoch_k_smooth))
        self._stoch_hist: deque[float] = deque(maxlen=int(config.stoch_d_smooth))
        self._prev_close: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        entry_sig, exit_sig = signals
        close = bar.close.as_double()
        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif entry_sig and not is_long:
            self._enter(OrderSide.BUY, close)

    def _stoch_rsi(self) -> float | None:
        if len(self._rsi_hist) < int(self.config.stoch_length):
            return None
        window = list(self._rsi_hist)
        hi = max(window)
        lo = min(window)
        if hi == lo:
            raw = 0.0
        else:
            raw = 100.0 * (window[-1] - lo) / (hi - lo)
        self._k_hist.append(raw)
        if len(self._k_hist) < int(self.config.stoch_k_smooth):
            return None
        k = sum(self._k_hist) / len(self._k_hist)
        self._stoch_hist.append(k)
        if len(self._stoch_hist) < int(self.config.stoch_d_smooth):
            return None
        return sum(self._stoch_hist) / len(self._stoch_hist)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_high = self._prev_high
        prev_low = self._prev_low

        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        if not self._ema_fast.initialized or not self._ema_slow.initialized:
            self._prev_close = close
            self._prev_high = high
            self._prev_low = low
            return None

        macd = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            self._prev_close = close
            self._prev_high = high
            self._prev_low = low
            return None
        macd_delta = macd - float(self._macd_signal.value)

        mf_fast = self._moon_fast.update(close)
        mf_slow = self._moon_slow.update(close)
        if mf_fast is None or mf_slow is None:
            self._prev_close = close
            self._prev_high = high
            self._prev_low = low
            return None
        moon_macd = mf_fast - mf_slow
        moon_signal = self._moon_signal.update(moon_macd)
        if moon_signal is None:
            self._prev_close = close
            self._prev_high = high
            self._prev_low = low
            return None
        moon_delta = moon_macd - moon_signal
        moon_line = 100.0 if moon_delta >= 0.0 else -100.0

        rsi_val = self._rsi.update(close)
        if rsi_val is not None:
            self._rsi_hist.append(rsi_val)
        stoch_rsi = self._stoch_rsi()

        uptrend = None
        downtrend = None
        if prev_close is not None and prev_high is not None and prev_low is not None:
            denom_up = prev_close + prev_high
            denom_down = prev_close + prev_low
            if denom_up > 0.0:
                uptrend = (close + high) / denom_up
            if denom_down > 0.0:
                downtrend = (close + low) / denom_down

        self._prev_close = close
        self._prev_high = high
        self._prev_low = low

        if not trade or uptrend is None or downtrend is None or stoch_rsi is None:
            return False, False

        entry_sig = macd_delta > 0.0 and uptrend > 1.0 and moon_line > 0.0
        stoch_ok = (not self.config.use_stoch_exit) or stoch_rsi > float(self.config.stoch_exit_level)
        exit_sig = (
            macd_delta < 0.0
            and downtrend < 1.0
            and moon_line < 0.0
            and stoch_ok
        )
        return entry_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._moon_fast.reset()
        self._moon_slow.reset()
        self._moon_signal.reset()
        self._macd_signal.reset()
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi = PineRsi(int(self.config.rsi_length))
        self._rsi_hist.clear()
        self._k_hist.clear()
        self._stoch_hist.clear()
        self._prev_close = None
        self._prev_high = None
        self._prev_low = None
        self._exit_pending = False
