from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vrsi-ema-vmacd-wavefinder"


class _Ema:
    """Wrap the repository-verified NautilusTrader EMA update interface."""

    def __init__(self, period: int) -> None:
        self.indicator = ExponentialMovingAverage(period)

    def update(self, value: float) -> float | None:
        self.indicator.update_raw(value)
        return self.indicator.value if self.indicator.initialized else None

    def reset(self) -> None:
        self.indicator.reset()


class _Sma:
    """Maintain a fixed-length simple moving average."""

    def __init__(self, period: int) -> None:
        self.values: deque[float] = deque(maxlen=period)
        self.period = period

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if len(self.values) < self.period:
            return None
        return sum(self.values) / self.period

    def reset(self) -> None:
        self.values.clear()


class _Rsi:
    """Calculate RSI with Wilder averages, matching the Pine source."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return None
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (self.average_gain * (self.period - 1) + gain) / self.period
            self.average_loss = (self.average_loss * (self.period - 1) + loss) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0 if self.average_gain > 0.0 else 50.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)
        return self.value

    def reset(self) -> None:
        self.previous = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class _StochasticRsi:
    """Return smoothed stochastic RSI K and D values once fully warmed."""

    def __init__(self, rsi_period: int, stoch_period: int, smooth_k: int, smooth_d: int) -> None:
        self.rsi = _Rsi(rsi_period)
        self.window: deque[float] = deque(maxlen=stoch_period)
        self.k_sma = _Sma(smooth_k)
        self.d_sma = _Sma(smooth_d)

    def update(self, value: float) -> tuple[float | None, float | None]:
        rsi = self.rsi.update(value)
        if rsi is None:
            return None, None
        self.window.append(rsi)
        if len(self.window) < self.window.maxlen:
            return None, None
        lowest = min(self.window)
        highest = max(self.window)
        raw = 0.0 if highest == lowest else 100.0 * (rsi - lowest) / (highest - lowest)
        k = self.k_sma.update(raw)
        if k is None:
            return None, None
        return k, self.d_sma.update(k)

    def reset(self) -> None:
        self.rsi.reset()
        self.window.clear()
        self.k_sma.reset()
        self.d_sma.reset()


class _Vmacd:
    """Calculate volume-weighted EMA difference and its signal histogram."""

    def __init__(self, short_period: int, long_period: int, signal_period: int) -> None:
        self.short_price = _Ema(short_period)
        self.short_volume = _Ema(short_period)
        self.long_price = _Ema(long_period)
        self.long_volume = _Ema(long_period)
        self.signal = _Ema(signal_period)

    def update(self, close: float, volume: float) -> float | None:
        short_price = self.short_price.update(volume * close)
        short_volume = self.short_volume.update(volume)
        long_price = self.long_price.update(volume * close)
        long_volume = self.long_volume.update(volume)
        if None in (short_price, short_volume, long_price, long_volume):
            return None
        if short_volume == 0.0 or long_volume == 0.0:
            return None
        difference = short_price / short_volume - long_price / long_volume
        signal = self.signal.update(difference)
        return None if signal is None else difference - signal

    def reset(self) -> None:
        self.short_price.reset()
        self.short_volume.reset()
        self.long_price.reset()
        self.long_volume.reset()
        self.signal.reset()


def entry_signal(
    *,
    lcount: int,
    k_values: tuple[float, ...],
    d: float,
    dm_values: tuple[float, ...],
    low_ema: float,
    close_sma: float,
    sma_values: tuple[float, ...],
) -> bool:
    """Return the three-way Pine entry condition for aligned completed bars."""
    first = (
        lcount > 1
        and len(k_values) >= 2
        and len(dm_values) >= 2
        and k_values[-1] - k_values[-2] > 3.0
        and k_values[-1] > d
        and k_values[-1] < 55.0
        and dm_values[-1] > dm_values[-2]
    )
    second = (
        len(k_values) >= 3
        and k_values[-2] - k_values[-3] < -2.0
        and k_values[-1] - k_values[-2] > 5.0
        and 35.0 < k_values[-1] < 80.0
    )
    third = (
        len(sma_values) >= 4
        and len(dm_values) >= 3
        and low_ema - close_sma > 0.05 * close_sma
        and all(sma_values[-1] > prior for prior in sma_values[-4:-1])
        and all(dm_values[-1] > prior for prior in dm_values[-3:-1])
    )
    return first or second or third


def exit_signal(close: float, close_sma: float, bcount: int, confirm_bars: int) -> bool:
    """Return whether either original long-position close condition is true."""
    return bcount == confirm_bars or close < 0.99 * close_sma


class VrsiEmaVmacdWavefinderConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the VRSI, EMA, and VMACD Wavefinder migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    confirm_bars: PositiveInt = 2
    short_period: PositiveInt = 12
    long_period: PositiveInt = 26
    smoothing_period: PositiveInt = 9
    length_rsi: PositiveInt = 14
    length_stoch: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 25.0
    overbought: PositiveFloat = 75.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.5
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.6
    warmup_days: PositiveInt = 45


class VrsiEmaVmacdWavefinder(Strategy):
    """Long-only daily-bar migration of FMZ strategy 432808.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap (source quote notional 10000 of 20000 capital -> 0.5 at leverage 1);
    ``stop_loss_pct`` (not in the source) exits from the actual average fill and latches
    reduce-only closes until flat.
    """

    def __init__(self, config: VrsiEmaVmacdWavefinderConfig) -> None:
        super().__init__(config)
        if config.length_rsi < 8:
            raise ValueError("RSI length must be at least eight")
        if config.length_stoch < 5:
            raise ValueError("Stochastic length must be at least five")
        if config.smooth_k < 3 or config.smooth_d < 3:
            raise ValueError("Stochastic smoothing lengths must be at least three")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.vmacd = _Vmacd(config.short_period, config.long_period, config.smoothing_period)
        self.close_stoch = _StochasticRsi(
            config.length_rsi,
            config.length_stoch,
            config.smooth_k,
            config.smooth_d,
        )
        self.low_stoch = _StochasticRsi(20, config.length_stoch, config.smooth_k, config.smooth_d)
        self.low_ema = _Ema(config.length)
        self.close_ema = _Ema(20)
        self.close_sma = _Sma(10)
        self.k_values: deque[float] = deque(maxlen=3)
        self.dm_values: deque[float] = deque(maxlen=3)
        self.sma_values: deque[float] = deque(maxlen=4)
        self.bcount = 0
        self.lcount = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, trade=True)

    def _process_bar(self, bar: Bar, *, trade: bool) -> None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        low_ema = self.low_ema.update(low)
        close_ema = self.close_ema.update(close)
        close_sma = self.close_sma.update(close)
        k, d = self.close_stoch.update(close)
        self.low_stoch.update(low)
        dm = self.vmacd.update(close, volume)

        self.bcount = self.bcount + 1 if low_ema is not None and close < low_ema else 0
        self.lcount = self.lcount + 1 if close_ema is not None and close > close_ema else 0
        if close_sma is not None:
            self.sma_values.append(close_sma)
        if k is not None:
            self.k_values.append(k)
        if dm is not None:
            self.dm_values.append(dm)
        if not trade:
            return
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if None in (low_ema, close_sma, k, d, dm):
            return
        if self._has_pending():
            return

        if is_long:
            if exit_signal(close, close_sma, self.bcount, self.config.confirm_bars):
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry_signal(
            lcount=self.lcount,
            k_values=tuple(self.k_values),
            d=d,
            dm_values=tuple(self.dm_values),
            low_ema=low_ema,
            close_sma=close_sma,
            sma_values=tuple(self.sma_values),
        ):
            self._enter(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.vmacd.reset()
        self.close_stoch.reset()
        self.low_stoch.reset()
        self.low_ema.reset()
        self.close_ema.reset()
        self.close_sma.reset()
        self.k_values.clear()
        self.dm_values.clear()
        self.sma_values.clear()
        self.bcount = 0
        self.lcount = 0
