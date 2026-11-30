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


class _Sma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._period:
            self.value = None
            return None
        self.value = sum(self._values) / self._period
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None


class _Ema:
    """Pine ``ema`` / ``ta.ema``: SMA-seeded exponential moving average."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            self._seed.clear()
            return self.value
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            self.value = None
            return None
        self.value = (max(self._highs) + min(self._lows)) / 2.0
        return self.value

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


STRATEGY_SLUG = "kumo-tk-macd-cmf-tsi-flip"


class KumoTkMacdCmfTsiFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 10
    kijun_period: PositiveInt = 30
    senkou_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    senkou_offset: PositiveInt = 26
    allow_long: bool = True
    allow_short: bool = True
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    macd_use_sma_osc: bool = True
    macd_use_sma_signal: bool = False
    cmf_length: PositiveInt = 10
    tsi_long: PositiveInt = 20
    tsi_short: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class KumoTkMacdCmfTsiFlip(Strategy):
    """Ichimoku TK/kumo + MACD hist + CMF + TSI sticky long/short flip.

    FMZ index 4575 (彩云策略Kairou-Strategy.md). Pine longs when tenkan>kijun,
    mom(close, offset-1)>0, close above displaced cloud, MACD histogram>0,
    CMF>0.1 and TSI>0; shorts on the inverse. ``strategy.entry`` flips;
    ``strategy.close`` only when the opposite side is disabled. MACD uses hl2
    SMA oscillator and EMA signal (Pine defaults). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. ``order_fraction`` replaces unspecified qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (legacy ``notional_fraction`` 0.30 maps to ``order_fraction``
    0.30 at venue leverage 1). An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending. A position without a strategy position record (for example after a
    restart) is closed.

    Changelog:
    - 2026-08-19: Wire ``macd_use_sma_osc`` to Pine ``sma_source`` SMA/EMA toggle.
    - 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
      stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KumoTkMacdCmfTsiFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        lag = int(config.senkou_offset)
        self._span_a: deque[float] = deque(maxlen=lag)
        self._span_b: deque[float] = deque(maxlen=lag)
        chikou_lag = int(config.chikou_offset)
        self._closes: deque[float] = deque(maxlen=chikou_lag)
        macd_osc = (
            _Sma(int(config.macd_fast))
            if config.macd_use_sma_osc
            else _Ema(int(config.macd_fast))
        )
        macd_osc_slow = (
            _Sma(int(config.macd_slow))
            if config.macd_use_sma_osc
            else _Ema(int(config.macd_slow))
        )
        self._fast_ma = macd_osc
        self._slow_ma = macd_osc_slow
        self._macd_signal = (
            _Sma(int(config.macd_signal))
            if config.macd_use_sma_signal
            else _Ema(int(config.macd_signal))
        )
        self._ad: deque[float] = deque(maxlen=int(config.cmf_length))
        self._vol: deque[float] = deque(maxlen=int(config.cmf_length))
        self._tsi_pc = _Ema(int(config.tsi_long))
        self._tsi_pc2 = _Ema(int(config.tsi_short))
        self._tsi_abs = _Ema(int(config.tsi_long))
        self._tsi_abs2 = _Ema(int(config.tsi_short))
        self._prev_close: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        bullish = state is not None and bool(state["bullish"])
        bearish = state is not None and bool(state["bearish"])
        self._trade(bar, bullish, bearish)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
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
        close = bar.close.as_double()
        if long_signal:
            if self.config.allow_long and not is_long:
                side = OrderSide.BUY
            else:
                if not self.config.allow_long and is_short:
                    self.close_all_positions(trade_id, reduce_only=True)
                return
        elif short_signal:
            if self.config.allow_short and not is_short:
                side = OrderSide.SELL
            else:
                if not self.config.allow_short and is_long:
                    self.close_all_positions(trade_id, reduce_only=True)
                return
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

    def _advance(self, bar: Bar) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        self._prev_close = close
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        tenkan = self._tenkan.value
        kijun = self._kijun.value
        senkou_b = self._senkou_b.value
        if tenkan is not None and kijun is not None:
            self._span_a.append((tenkan + kijun) / 2.0)
        if senkou_b is not None:
            self._span_b.append(senkou_b)
        self._closes.append(close)
        src = (high + low) / 2.0
        fast = self._fast_ma.update(src)
        slow = self._slow_ma.update(src)
        hist: float | None = None
        if fast is not None and slow is not None:
            macd = fast - slow
            signal = self._macd_signal.update(macd)
            if signal is not None:
                hist = macd - signal
        ad = 0.0 if high == low else ((2.0 * close - low - high) / (high - low)) * volume
        self._ad.append(ad)
        self._vol.append(volume)
        cmf: float | None = None
        if len(self._vol) == self._vol.maxlen:
            vol_sum = sum(self._vol)
            if vol_sum != 0.0:
                cmf = sum(self._ad) / vol_sum
        tsi: float | None = None
        if prev_close is not None:
            change = close - prev_close
            pc = self._tsi_pc.update(change)
            abs_pc = self._tsi_abs.update(abs(change))
            if pc is not None and abs_pc is not None:
                pc2 = self._tsi_pc2.update(pc)
                abs2 = self._tsi_abs2.update(abs_pc)
                if pc2 is not None and abs2 is not None and abs2 != 0.0:
                    tsi = 100.0 * pc2 / abs2
        chikou_lag = int(self.config.chikou_offset)
        senkou_lag = int(self.config.senkou_offset)
        ready = (
            tenkan is not None
            and kijun is not None
            and len(self._closes) >= chikou_lag
            and len(self._span_a) >= senkou_lag
            and len(self._span_b) >= senkou_lag
            and hist is not None
            and cmf is not None
            and tsi is not None
        )
        if not ready:
            return None
        lagged_close = self._closes[0]
        ss_high = max(self._span_a[0], self._span_b[0])
        ss_low = min(self._span_a[0], self._span_b[0])
        mom = close - lagged_close
        bullish = (
            tenkan > kijun
            and mom > 0.0
            and close > ss_high
            and hist > 0.0
            and cmf > 0.1
            and tsi > 0.0
        )
        bearish = (
            tenkan < kijun
            and mom < 0.0
            and close < ss_low
            and hist < 0.0
            and cmf < -0.1
            and tsi < 0.0
        )
        return {"bullish": bullish, "bearish": bearish, "close": close}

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
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._span_a.clear()
        self._span_b.clear()
        self._closes.clear()
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._macd_signal.reset()
        self._ad.clear()
        self._vol.clear()
        self._tsi_pc.reset()
        self._tsi_pc2.reset()
        self._tsi_abs.reset()
        self._tsi_abs2.reset()
        self._prev_close = None
