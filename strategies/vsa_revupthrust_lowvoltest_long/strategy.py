from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vsa-revupthrust-lowvoltest-long"


@dataclass(frozen=True)
class _Ohlcv:
    open: float
    high: float
    low: float
    close: float
    volume: float


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value = 0.0
        self.initialized = False
        self._prev_close: float | None = None
        self._count = 0
        self._sum = 0.0

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        self._count += 1
        if self._count <= self.period:
            self._sum += tr
            if self._count == self.period:
                self.value = self._sum / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + tr) / self.period


class VsaRevupthrustLowvoltestLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vol_avg_length: PositiveInt = 40
    spread_avg_length: PositiveInt = 80
    short_min_period: PositiveInt = 2
    short_max_period: PositiveInt = 8
    long_min_period: PositiveInt = 10
    long_max_period: PositiveInt = 40
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38
    warmup_days: PositiveInt = 120


class VsaRevupthrustLowvoltestLong(Strategy):
    """VSA rev-upthrust / low-volume test long with upthrust close.

    FMZ index 5177 — Quantitative-Trend-Strategy-Based-on-Multi-factor.md
    (volume spread analysis). Executable Pine enters long on
    ``(upbar and revupthrust[1]) or lowvoltest2`` and closes on
    ``upthrustbartrue``. Long-only. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; ``stop_loss_pct`` (not in the source) exits from the actual average
    fill and latches reduce-only closes until flat.
    """

    def __init__(self, config: VsaRevupthrustLowvoltestLongConfig) -> None:
        super().__init__(config)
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
        self.signal_bar_type = config.bar_type
        maxlen = max(int(config.spread_avg_length), int(config.vol_avg_length) + 30, 60) + 5
        self._bars: deque[_Ohlcv] = deque(maxlen=maxlen)
        self._volavg_hist: deque[float] = deque(maxlen=31)
        self._atr_short_min = _WilderAtr(int(config.short_min_period))
        self._atr_short_max = _WilderAtr(int(config.short_max_period))
        self._atr_long_min = _WilderAtr(int(config.long_min_period))
        self._atr_long_max = _WilderAtr(int(config.long_max_period))
        self._prev_revupthrust = False
        self._prev_lowvoltest = False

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
        enter_long, close_long = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        if close_long and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter(bar.close.as_double())

    @staticmethod
    def _sma(values: deque[float]) -> float | None:
        if not values:
            return None
        return sum(values) / len(values)

    @staticmethod
    def _stdev(values: deque[float]) -> float:
        if len(values) < 2:
            return 0.0
        mean = sum(values) / len(values)
        return (sum((x - mean) ** 2 for x in values) / len(values)) ** 0.5

    @staticmethod
    def _closepos(close: float, low: float, spread: float) -> int:
        if spread <= 0.0:
            return 3
        if close <= spread * 0.2 + low:
            return 1
        if close <= spread * 0.4 + low:
            return 2
        if close <= spread * 0.6 + low:
            return 3
        if close <= spread * 0.8 + low:
            return 4
        return 5

    @staticmethod
    def _volpos(volume: float, volavg: float) -> int:
        if volume > volavg * 2.0:
            return 1
        if volume > volavg * 1.3:
            return 2
        if volume > volavg:
            return 3
        if volume < volavg and volume > volavg * 0.7:
            return 4
        return 5

    def _rwh(self, period_min: int, period_max: int, atr_min: _WilderAtr, atr_max: _WilderAtr) -> tuple[float, float]:
        bars = list(self._bars)
        if len(bars) < period_max + 1 or not atr_min.initialized or not atr_max.initialized:
            return 0.0, 0.0
        high = bars[-1].high
        low = bars[-1].low
        ref_low_min = bars[-1 - period_min].low if len(bars) > period_min else bars[0].low
        ref_low_max = bars[-1 - period_max].low if len(bars) > period_max else bars[0].low
        ref_high_min = bars[-1 - period_min].high if len(bars) > period_min else bars[0].high
        ref_high_max = bars[-1 - period_max].high if len(bars) > period_max else bars[0].high
        rwh_min = (high - ref_low_min) / (atr_min.value * sqrt(period_min))
        rwh_max = (high - ref_low_max) / (atr_max.value * sqrt(period_max))
        rwl_min = (ref_high_min - low) / (atr_min.value * sqrt(period_min))
        rwl_max = (ref_high_max - low) / (atr_max.value * sqrt(period_max))
        return max(rwh_min, rwh_max), max(rwl_min, rwl_max)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        o = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        spread = high - low

        self._atr_short_min.update(high, low, close)
        self._atr_short_max.update(high, low, close)
        self._atr_long_min.update(high, low, close)
        self._atr_long_max.update(high, low, close)
        self._bars.append(_Ohlcv(o, high, low, close, volume))

        vol_window = int(self.config.vol_avg_length)
        spread_window = int(self.config.spread_avg_length)
        vols = [b.volume for b in list(self._bars)[-vol_window:]]
        spreads = [b.high - b.low for b in list(self._bars)[-spread_window:]]
        volavg = self._sma(deque(vols, maxlen=vol_window))
        avgspread = self._sma(deque(spreads, maxlen=spread_window))
        enter_long = close_long = False
        if volavg is None or avgspread is None or len(self._bars) < 3:
            return enter_long, close_long

        self._volavg_hist.append(volavg)
        prev = self._bars[-2]
        prev2 = self._bars[-3]
        upbar = close > prev.close
        downbar = close < prev.close
        widerangebar = spread > 1.5 * avgspread
        lowvolume = volume < prev.volume and volume < prev2.volume
        upclose = close >= spread * 0.7 + low
        downclose = close <= spread * 0.3 + low
        highvolume = volume > prev.volume and prev.volume > prev2.volume

        rwhs, rwls = self._rwh(
            int(self.config.short_min_period),
            int(self.config.short_max_period),
            self._atr_short_min,
            self._atr_short_max,
        )
        rwhl, rwll = self._rwh(
            int(self.config.long_min_period),
            int(self.config.long_max_period),
            self._atr_long_min,
            self._atr_long_max,
        )
        j = rwhs - rwls
        upmajor = 1 if j > 1.0 else (-1 if j < -1.0 else 0)
        upminor = 1 if rwhl > 1.0 else -1

        closepos = self._closepos(close, low, spread)
        volpos = self._volpos(volume, volavg)

        revupthrust = (
            upmajor < 0
            and upbar
            and upclose
            and volume > prev.volume
            and volume > volavg
            and widerangebar
            and prev.close < prev2.close
            and prev.close <= (prev.high - prev.low) * 0.3 + prev.low
            and upminor < 0
        )
        lowvoltest = (
            low == min(b.low for b in list(self._bars)[-5:])
            and upclose
            and lowvolume
        )
        lowvoltest2 = self._prev_lowvoltest and upbar and upclose
        upthrustbartrue = (
            widerangebar
            and closepos == 1
            and upmajor > 0
            and high > prev.high
            and volpos < 4
        )

        if trade:
            enter_long = (upbar and self._prev_revupthrust) or lowvoltest2
            close_long = upthrustbartrue

        self._prev_revupthrust = revupthrust
        self._prev_lowvoltest = lowvoltest
        return enter_long, close_long

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._bars.clear()
        self._volavg_hist.clear()
        self._prev_revupthrust = False
        self._prev_lowvoltest = False
