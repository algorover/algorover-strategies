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


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._avg_gain = sum(self._seed_gains) / self.period
                self._avg_loss = sum(self._seed_losses) / self.period
                if self._avg_loss == 0.0:
                    self.value = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    self.value = 100.0 - 100.0 / (1.0 + rs)
        else:
            assert self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            if self._avg_loss == 0.0:
                self.value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev_close = close


class _VwmaStream:
    def __init__(self, period: int) -> None:
        self.period = period
        self._pv: deque[float] = deque(maxlen=period)
        self._vol: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, price: float, volume: float) -> None:
        self._pv.append(price * volume)
        self._vol.append(volume)
        if len(self._pv) == self.period:
            total_vol = sum(self._vol)
            self.value = sum(self._pv) / total_vol if total_vol > 0.0 else price

    def reset(self) -> None:
        self._pv.clear()
        self._vol.clear()
        self.value = None


STRATEGY_SLUG = "hawk-eye-macd-stoch-vwma-flip"


class HawkEyeMacdStochVwmaFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 21
    slow_length: PositiveInt = 55
    stoch_length: PositiveInt = 8
    stoch_smooth: PositiveInt = 5
    rsi_length: PositiveInt = 8
    rsi_stoch_length: PositiveInt = 21
    rsi_stoch_smooth_k: PositiveInt = 5
    rsi_stoch_smooth_d: PositiveInt = 5
    vwma_fast_length: PositiveInt = 55
    vwma_slow_length: PositiveInt = 144
    stoch_oversold: PositiveFloat = 30.0
    stoch_overbought: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class HawkEyeMacdStochVwmaFlip(Strategy):
    """Hawk Eye 1H multi-indicator momentum flip.

    FMZ index 5775 (鹰眼短线交易策略Hawk-Eye-Short-term-Trading-Strategy.md). Long when
    custom MACD (EMA21-EMA55) rises two bars, fast VWMA(55) < VWMA(144), price stoch
    K>D, and RSI-stoch K<30; mirror for shorts. Source ``period: 1d`` chart comment but
    executable ``basePeriod: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders; it never opens while the opposite position is live. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed signal bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing pending. A
    position without a strategy position record (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: HawkEyeMacdStochVwmaFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = ExponentialMovingAverage(int(config.fast_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        stoch_len = int(config.stoch_length)
        self._highs: deque[float] = deque(maxlen=stoch_len)
        self._lows: deque[float] = deque(maxlen=stoch_len)
        self._vslow_sma = SimpleMovingAverage(int(config.stoch_smooth))
        self._rsi_stoch_k_sma = SimpleMovingAverage(int(config.rsi_stoch_smooth_k))
        self._rsi_stoch_d_sma = SimpleMovingAverage(int(config.rsi_stoch_smooth_d))
        rsi_stoch_len = int(config.rsi_stoch_length)
        self._rsi_vals: deque[float] = deque(maxlen=rsi_stoch_len)
        self._vwma_fast = _VwmaStream(int(config.vwma_fast_length))
        self._vwma_slow = _VwmaStream(int(config.vwma_slow_length))
        self._prev_macd1: float | None = None
        self._prev_macd2: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
        if self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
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
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        self._rsi.update(close)
        self._vwma_fast.update(close, volume)
        self._vwma_slow.update(close, volume)

        self._highs.append(high)
        self._lows.append(low)

        vfast = vslow = k_val = None
        if len(self._highs) == int(self.config.stoch_length):
            hh = max(self._highs)
            ll = min(self._lows)
            span = hh - ll
            vfast = 100.0 * (close - ll) / span if span > 0.0 else 50.0
            self._vslow_sma.update_raw(vfast)
            if self._vslow_sma.initialized:
                vslow = float(self._vslow_sma.value)

        if self._rsi.initialized:
            self._rsi_vals.append(float(self._rsi.value))
            if len(self._rsi_vals) == int(self.config.rsi_stoch_length):
                rsi_hh = max(self._rsi_vals)
                rsi_ll = min(self._rsi_vals)
                rsi_span = rsi_hh - rsi_ll
                rsi_raw = (
                    100.0 * (float(self._rsi.value) - rsi_ll) / rsi_span
                    if rsi_span > 0.0
                    else 50.0
                )
                self._rsi_stoch_k_sma.update_raw(rsi_raw)
                if self._rsi_stoch_k_sma.initialized:
                    k_raw = float(self._rsi_stoch_k_sma.value)
                    self._rsi_stoch_d_sma.update_raw(k_raw)
                    if self._rsi_stoch_d_sma.initialized:
                        k_val = k_raw

        long_sig = short_sig = False
        macd = None
        if self._fast_ema.initialized and self._slow_ema.initialized:
            macd = float(self._fast_ema.value) - float(self._slow_ema.value)
            if (
                trade
                and macd is not None
                and self._prev_macd1 is not None
                and self._prev_macd2 is not None
                and vfast is not None
                and vslow is not None
                and k_val is not None
                and self._vwma_fast.initialized
                and self._vwma_slow.initialized
            ):
                long_macd = macd > self._prev_macd1 > self._prev_macd2
                short_macd = macd < self._prev_macd1 < self._prev_macd2
                long_sig = (
                    long_macd
                    and float(self._vwma_fast.value) < float(self._vwma_slow.value)
                    and vfast > vslow
                    and k_val < float(self.config.stoch_oversold)
                )
                short_sig = (
                    short_macd
                    and float(self._vwma_fast.value) > float(self._vwma_slow.value)
                    and vfast < vslow
                    and k_val > float(self.config.stoch_overbought)
                )
            if macd is not None:
                self._prev_macd2 = self._prev_macd1
                self._prev_macd1 = macd

        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._highs.clear()
        self._lows.clear()
        self._vslow_sma.reset()
        self._rsi_stoch_k_sma.reset()
        self._rsi_stoch_d_sma.reset()
        self._rsi_vals.clear()
        self._vwma_fast.reset()
        self._vwma_slow.reset()
        self._vslow_sma.reset()
        self._prev_macd1 = None
        self._prev_macd2 = None
