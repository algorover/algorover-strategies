from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kama-hull-supertrend-cloud"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


class _ClassicSuperTrendLine:
    def __init__(self, multiplier: float) -> None:
        self.multiplier = multiplier
        self.up: float | None = None
        self.down: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> float | None:
        raw_up = (high + low) / 2.0 - self.multiplier * atr
        raw_down = (high + low) / 2.0 + self.multiplier * atr
        if self.up is None or self.down is None:
            prior_up, prior_down, prior_trend = raw_up, raw_down, self.trend
            self.up, self.down = raw_up, raw_down
        else:
            prior_up, prior_down, prior_trend = self.up, self.down, self.trend
            prev_close = close if self.prev_close is None else self.prev_close
            self.up = max(raw_up, prior_up) if prev_close > prior_up else raw_up
            self.down = min(raw_down, prior_down) if prev_close < prior_down else raw_down
        if prior_trend == -1 and close > prior_down:
            self.trend = 1
        elif prior_trend == 1 and close < prior_up:
            self.trend = -1
        self.prev_close = close
        return self.up if self.trend == 1 else self.down

    def reset(self) -> None:
        self.up = self.down = self.prev_close = None
        self.trend = 1


class KamaHullSupertrendCloudConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kama_length: PositiveInt = 20
    hull_length: PositiveInt = 20
    atr_factor: PositiveFloat = 2.0
    atr_period: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KamaHullSupertrendCloud(Strategy):
    """Long-only KAMA + Hull + SuperTrend cloud breakout strategy.

    FMZ index 2983 (Trend-Following-Strategy-Based-on-Triple-Indicator-Cloud-Pattern.md).
    Cloud top/bottom are max/min of KAMA(ohlc4), Hull(KAMA), and classic SuperTrend.
    Enter long on high crossing above cloud top; exit when low crosses under cloud
    bottom or close falls below it. Pine has no short entries.

    Changelog:
    - 2026-08-12: KAMA signal uses ``ohlc4[length]`` (length bars ago) and
      ``sum`` of ``length`` noise terms; first seed follows Pine ``nz(nAMA[1])``
      (starts from 0 → ``nsmooth * price``) instead of seeding with price.

    The cloud-bottom exits move with the indicators every bar, so they are signal
    exits rather than a loss bound. An exit followed by a same-bar breakout sizes
    with the still-open position counted in the Runtime exposure snapshot.

    Managed runtime: one long position sized by the shared capital-fraction decision
    against the Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit
    closes reduce-only when a completed bar low breaches the percentage below the
    actual average fill, then latches (cancel open orders, keep closing) until flat
    with nothing pending; no entry is placed on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: KamaHullSupertrendCloudConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self._supertrend = _ClassicSuperTrendLine(float(config.atr_factor))
        self._kama = 0.0
        self._kama_ready = False
        # Pine needs ohlc4[Lengthkaufman] plus Lengthkaufman noise samples.
        self._price_hist: deque[float] = deque(maxlen=int(config.kama_length) + 1)
        self._noise_hist: deque[float] = deque(maxlen=int(config.kama_length))
        hull_sqrt = max(1, round(math.sqrt(int(config.hull_length))))
        self._kama_hist: deque[float] = deque(maxlen=int(config.hull_length) * 2)
        self._hull_raw_hist: deque[float] = deque(maxlen=hull_sqrt * 2)
        self._prev_top: float | None = None
        self._prev_bottom: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_top = self._prev_top
        prior_bottom = self._prev_bottom
        prior_high = self._prev_high
        prior_low = self._prev_low
        top, bottom, ready = self._advance(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending or (is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )):
            if self._latch_exit(is_long):
                return
            is_long = False
        if (
            not ready
            or prior_top is None
            or prior_bottom is None
            or prior_high is None
            or prior_low is None
            or self._has_pending()
        ):
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        long_break = prior_high <= prior_top and high > top
        exit_low = prior_low >= prior_bottom and low < bottom
        exit_close = close < bottom

        if is_long and (exit_low or exit_close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if long_break and not is_long:
            self._enter(close)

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
        """Percent stop from the actual average fill; a missing record fails closed."""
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

    def _advance(self, bar: Bar) -> tuple[float, float, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        ohlc4 = (open_ + high + low + close) / 4.0

        self._price_hist.append(ohlc4)
        if len(self._price_hist) >= 2:
            self._noise_hist.append(abs(ohlc4 - self._price_hist[-2]))
        kama_len = int(self.config.kama_length)
        if len(self._price_hist) > kama_len and len(self._noise_hist) >= kama_len:
            signal = abs(ohlc4 - self._price_hist[0])
            noise = sum(self._noise_hist)
            eff = signal / noise if noise != 0.0 else 0.0
            smooth = (eff * (0.666 - 0.0645) + 0.0645) ** 2
            # Pine: nAMA := nz(nAMA[1]) + nsmooth * (xPrice - nz(nAMA[1]))
            # with nAMA starting at 0, so the first valid bar is nsmooth * price.
            self._kama += smooth * (ohlc4 - self._kama)
            self._kama_ready = True

        self.atr.update_raw(high, low, close)
        st_line = None
        if self.atr.initialized:
            st_line = self._supertrend.update(high, low, close, self.atr.value)

        hull = None
        if self._kama_ready:
            self._kama_hist.append(self._kama)
            hull_half = max(1, round(int(self.config.hull_length) / 2))
            hull_sqrt = max(1, round(math.sqrt(int(self.config.hull_length))))
            wma_half = _wma(self._kama_hist, hull_half)
            wma_full = _wma(self._kama_hist, int(self.config.hull_length))
            if wma_half is not None and wma_full is not None:
                hull_raw = 2.0 * wma_half - wma_full
                self._hull_raw_hist.append(hull_raw)
                hull = _wma(self._hull_raw_hist, hull_sqrt)

        if not self._kama_ready or hull is None or st_line is None:
            self._prev_high = high
            self._prev_low = low
            return 0.0, 0.0, False

        top = max(st_line, hull, self._kama)
        bottom = min(st_line, hull, self._kama)
        self._prev_top = top
        self._prev_bottom = bottom
        self._prev_high = high
        self._prev_low = low
        return top, bottom, True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.atr.reset()
        self._supertrend.reset()
        self._kama = 0.0
        self._kama_ready = False
        self._price_hist.clear()
        self._noise_hist.clear()
        self._kama_hist.clear()
        self._hull_raw_hist.clear()
        self._prev_top = None
        self._prev_bottom = None
        self._prev_high = None
        self._prev_low = None
