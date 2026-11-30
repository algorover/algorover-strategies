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


STRATEGY_SLUG = "pivot-volume-atr-trail"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _PivotBandTracker:
    """Pine ``fixnan(pivothigh/pivotlow(left,right)[1])`` levels."""

    def __init__(self, left: int, right: int) -> None:
        self.left = left
        self.right = right
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
        self._ph_raw_prev: float | None = None
        self._pl_raw_prev: float | None = None
        self._resistance: float | None = None
        self._support: float | None = None

    def levels(self) -> tuple[float | None, float | None]:
        return self._resistance, self._support

    def update(self, high: float, low: float) -> None:
        ph_raw = None
        pl_raw = None
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) >= self.left + self.right + 1:
            highs = list(self._highs)
            lows = list(self._lows)
            center_idx = len(highs) - 1 - self.right
            start = center_idx - self.left
            end = center_idx + self.right + 1
            center_high = highs[center_idx]
            center_low = lows[center_idx]
            if center_high == max(highs[start:end]):
                ph_raw = center_high
            if center_low == min(lows[start:end]):
                pl_raw = center_low

        if self._ph_raw_prev is not None:
            self._resistance = self._ph_raw_prev
        if self._pl_raw_prev is not None:
            self._support = self._pl_raw_prev

        self._ph_raw_prev = ph_raw
        self._pl_raw_prev = pl_raw

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._ph_raw_prev = None
        self._pl_raw_prev = None
        self._resistance = None
        self._support = None


class WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._seed: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + tr) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._seed.clear()


class PivotVolumeAtrTrailConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 10
    right_bars: PositiveInt = 15
    volume_break_threshold: PositiveFloat = 20.0
    ema_length: PositiveInt = 150
    atr_length: PositiveInt = 14
    atr_trail_long_mult: PositiveFloat = 3.2
    atr_trail_short_mult: PositiveFloat = 3.2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotVolumeAtrTrail(Strategy):
    """Pivot S/R volume breakout with ATR trailing stops.

    FMZ index 3427 (基于支撑阻力与均量突破的跟踪止损策略Support-and-Resistance-Strategy-with-Volume-Breakout-and-Trailing-Stop-Loss.md).
    Resistance/support from ``fixnan(pivothigh/pivotlow(L,R)[1])``; long on
    resistance crossover with volume oscillator and EMA filter; ATR trail stop
    refreshed each bar.     Indian session window (0915-1445) and 14:55 flat omitted
    for 24/7 crypto perps. Entries require flat at bar open (``opentrades==0``).
    Source ``period: 30m`` → ``30-MINUTE-LAST-EXTERNAL``. Review 2026-08-14:
    block same-bar re-entry after trail stop.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The close-anchored ATR trail is re-anchored every
    bar and is kept, but it is not a loss exit, so ``stop_loss_pct`` closes when a completed
    bar breaches that distance from the actual average entry (also after a restart); a net
    position without a strategy position record is closed. Risk exits latch until flat with
    nothing pending. Entries still require a flat account at bar open (no reversals).
    """

    def __init__(self, config: PivotVolumeAtrTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotBandTracker(int(config.left_bars), int(config.right_bars))
        self._atr = WilderAtr(int(config.atr_length))
        self._vol_ema5: float | None = None
        self._vol_ema10: float | None = None
        self._trend_ema: float | None = None
        self._prev_close: float | None = None
        self._trail_stop_price = 0.0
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
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                self._trail_stop_price = 0.0
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        long_entry, short_entry, close, high, low, long_trail, short_trail = signals
        had_position = is_long or is_short

        if is_long and self._trail_stop_price > 0.0 and low <= self._trail_stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._trail_stop_price = 0.0
            is_long = False
        elif is_short and self._trail_stop_price > 0.0 and high >= self._trail_stop_price:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._trail_stop_price = 0.0
            is_short = False

        if is_long:
            self._trail_stop_price = long_trail
            if low <= self._trail_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_stop_price = 0.0
                return

        if is_short:
            self._trail_stop_price = short_trail
            if high >= self._trail_stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._trail_stop_price = 0.0
                return

        # Pine requires strategy.opentrades==0 at bar open; no same-bar re-entry after trail exit.
        if long_entry and not is_long and not is_short and not had_position:
            if self._enter(OrderSide.BUY, close):
                self._trail_stop_price = long_trail
        elif short_entry and not is_short and not is_long and not had_position:
            if self._enter(OrderSide.SELL, close):
                self._trail_stop_price = short_trail

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = float(bar.volume)

        self._pivots.update(high, low)
        atr_val = self._atr.update(high, low, close)
        self._vol_ema5 = ema_next(self._vol_ema5, volume, 5)
        self._vol_ema10 = ema_next(self._vol_ema10, volume, 10)
        self._trend_ema = ema_next(self._trend_ema, close, int(self.config.ema_length))

        resistance, support = self._pivots.levels()
        prev_close = self._prev_close
        self._prev_close = close

        if (
            atr_val is None
            or self._vol_ema5 is None
            or self._vol_ema10 is None
            or self._trend_ema is None
            or resistance is None
            or support is None
            or prev_close is None
            or self._vol_ema10 == 0.0
        ):
            return None

        osc_vol = 100.0 * (self._vol_ema5 - self._vol_ema10) / self._vol_ema10
        long_trail = close - atr_val * float(self.config.atr_trail_long_mult)
        short_trail = close + atr_val * float(self.config.atr_trail_short_mult)

        body_up = close - open_
        lower_wick = open_ - low
        upper_wick = high - open_
        long_body_ok = not (lower_wick > body_up)
        short_body_ok = not (open_ - close < upper_wick)

        crossed_up = prev_close <= resistance < close
        crossed_down = prev_close >= support > close
        vol_ok = osc_vol > float(self.config.volume_break_threshold)

        long_entry = (
            crossed_up
            and vol_ok
            and long_body_ok
            and close >= self._trend_ema
        )
        short_entry = (
            crossed_down
            and vol_ok
            and short_body_ok
            and close <= self._trend_ema
        )

        if not trade:
            return None
        return long_entry, short_entry, close, high, low, long_trail, short_trail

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
        self._pivots.reset()
        self._atr.reset()
        self._vol_ema5 = None
        self._vol_ema10 = None
        self._trend_ema = None
        self._prev_close = None
        self._trail_stop_price = 0.0
        self._exit_pending = False
