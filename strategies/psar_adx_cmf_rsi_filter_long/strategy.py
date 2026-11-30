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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-adx-cmf-rsi-filter-long"

class _FeBinSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self.uptrend = True
        self.ep: float | None = None
        self.sar: float | None = None
        self.af = start
        self.next_bar_sar: float | None = None
        self._bar_index = -1
        self._prev_low = 0.0
        self._prev_high = 0.0
        self._prev_close = 0.0
        self._low_m2 = 0.0
        self._high_m2 = 0.0

    def on_bar(self, high: float, low: float, close: float) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            self._prev_low = low
            self._prev_high = high
            self._prev_close = close
            return
        first_trend_bar = False
        sar = self.next_bar_sar
        if self._bar_index == 1:
            if close > self._prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = self._prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = self._prev_high
                prev_ep = low
            first_trend_bar = True
            sar = prev_sar + self._start * (prev_ep - prev_sar)
        elif sar is not None:
            if self.uptrend:
                if sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    sar = max(self.ep if self.ep is not None else high, high)
                    self.ep = low
                    self.af = self._start
            else:
                if sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    sar = min(self.ep if self.ep is not None else low, low)
                    self.ep = high
                    self.af = self._start
        if not first_trend_bar and sar is not None and self.ep is not None:
            if self.uptrend:
                if high > self.ep:
                    self.ep = high
                    self.af = min(self.af + self._increment, self._maximum)
            else:
                if low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self._increment, self._maximum)
        if sar is not None:
            if self.uptrend:
                sar = min(sar, self._prev_low)
                if self._bar_index > 1:
                    sar = min(sar, self._low_m2)
            else:
                sar = max(sar, self._prev_high)
                if self._bar_index > 1:
                    sar = max(sar, self._high_m2)
        self.sar = sar
        if sar is not None and self.ep is not None:
            self.next_bar_sar = sar + self.af * (self.ep - sar)
        else:
            self.next_bar_sar = None
        self._low_m2 = self._prev_low
        self._high_m2 = self._prev_high
        self._prev_low = low
        self._prev_high = high
        self._prev_close = close


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._prev_close: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._warmup_gains: deque[float] = deque(maxlen=period)
        self._warmup_losses: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if len(self._warmup_gains) < self._period:
            self._warmup_gains.append(gain)
            self._warmup_losses.append(loss)
            if len(self._warmup_gains) == self._period:
                self._avg_gain = sum(self._warmup_gains) / self._period
                self._avg_loss = sum(self._warmup_losses) / self._period
        else:
            self._avg_gain = (self._avg_gain * (self._period - 1) + gain) / self._period
            self._avg_loss = (self._avg_loss * (self._period - 1) + loss) / self._period
        self._prev_close = close
        if len(self._warmup_gains) < self._period:
            return None
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _Adx:
    def __init__(self, di_length: int, adx_length: int) -> None:
        self._di_length = di_length
        self._adx_length = adx_length
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._tr_rma = 0.0
        self._plus_rma = 0.0
        self._minus_rma = 0.0
        self._adx_rma = 0.0
        self._count = 0
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_high is None:
            self._prev_high = high
            self._prev_low = low
            self._prev_close = close
            return None
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._count += 1
        if self._count <= self._di_length:
            self._tr_rma += tr
            self._plus_rma += plus_dm
            self._minus_rma += minus_dm
            if self._count < self._di_length:
                self._prev_high = high
                self._prev_low = low
                self._prev_close = close
                return None
            self._tr_rma /= self._di_length
            self._plus_rma /= self._di_length
            self._minus_rma /= self._di_length
        else:
            alpha = 1.0 / self._di_length
            self._tr_rma = (1.0 - alpha) * self._tr_rma + alpha * tr
            self._plus_rma = (1.0 - alpha) * self._plus_rma + alpha * plus_dm
            self._minus_rma = (1.0 - alpha) * self._minus_rma + alpha * minus_dm
        plus = 100.0 * self._plus_rma / self._tr_rma if self._tr_rma else 0.0
        minus = 100.0 * self._minus_rma / self._tr_rma if self._tr_rma else 0.0
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        if self.value is None and self._count == self._di_length:
            self._adx_rma = dx
            self.value = dx
        elif self.value is not None:
            alpha = 1.0 / self._adx_length
            self._adx_rma = (1.0 - alpha) * self._adx_rma + alpha * dx
            self.value = self._adx_rma
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        return self.value


class _Cmf:
    def __init__(self, length: int) -> None:
        self._ad_values: deque[float] = deque(maxlen=length)
        self._volumes: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        if high == low:
            ad = 0.0
        else:
            ad = ((2.0 * close - low - high) / (high - low)) * volume
        self._ad_values.append(ad)
        self._volumes.append(volume)
        if len(self._volumes) < self._volumes.maxlen:
            return None
        vol_sum = sum(self._volumes)
        self.value = sum(self._ad_values) / vol_sum if vol_sum else 0.0
        return self.value


class PsarAdxCmfRsiFilterLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 1.02
    sar_increment: PositiveFloat = 1.02
    sar_maximum: PositiveFloat = 1.2
    rsi_length: PositiveInt = 50
    middle_rsi: PositiveFloat = 49.0
    cmf_length: PositiveInt = 20
    adx_length: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_ema_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PsarAdxCmfRsiFilterLong(Strategy):
    """Daily PSAR reversal entry with ADX, CMF, and RSI filters; close-only exit.

    FMZ index 5475 (跨周期趋势追踪型量化策略An-Intraday-Trend-Following-Quantitative-Strategy-Based-on-Multi-indicator-Condition-Filtering.md).
    Pine ``strategy.entry("long")`` when ``not uptrend`` with RSI/ADX/CMF filters;
    ``strategy.close('long')`` on the symmetric bearish stack. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes when a completed bar low breaches the percentage below the actual average entry
    price, then latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; the source signal close is unchanged.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: PsarAdxCmfRsiFilterLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _FeBinSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._adx = _Adx(int(config.di_length), int(config.adx_length))
        self._cmf = _Cmf(int(config.cmf_length))
        self._adx_ema = ExponentialMovingAverage(int(config.adx_ema_length))
        self._exit_pending = False
        self._deferred_entry = None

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
        long_sig, close_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and (not is_long or self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        ))
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self._has_pending():
            return
        if close_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif long_sig and not is_long:
            self._enter(bar.close.as_double())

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
        self._sar.on_bar(high, low, close)
        rsi_val = self._rsi.update(close)
        adx_val = self._adx.update(high, low, close)
        cmf_val = self._cmf.update(high, low, close, volume)
        ema_sig: float | None = None
        if adx_val is not None:
            self._adx_ema.update_raw(adx_val)
            if self._adx_ema.initialized:
                ema_sig = float(self._adx_ema.value)
        long_sig = close_sig = False
        if (
            trade
            and rsi_val is not None
            and adx_val is not None
            and cmf_val is not None
            and ema_sig is not None
            and self._sar._bar_index >= 1
        ):
            long_sig = (
                not self._sar.uptrend
                and rsi_val > float(self.config.middle_rsi)
                and adx_val > ema_sig
                and cmf_val > 0.0
            )
            close_sig = (
                self._sar.uptrend
                and rsi_val < float(self.config.middle_rsi)
                and adx_val < ema_sig
                and cmf_val < 0.0
            )
        return long_sig, close_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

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
        self._sar = _FeBinSar(
            float(self.config.sar_start),
            float(self.config.sar_increment),
            float(self.config.sar_maximum),
        )
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._adx = _Adx(int(self.config.di_length), int(self.config.adx_length))
        self._cmf = _Cmf(int(self.config.cmf_length))
        self._adx_ema.reset()
        self._exit_pending = False
