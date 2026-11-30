from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "williams-fractal-ema-rsi-bracket-flip"


def _up_fractal(highs: list[float], n: int) -> bool:
    if len(highs) < 2 * n + 1:
        return False
    center_idx = len(highs) - 1 - n
    center = highs[center_idx]
    upflag_down = all(highs[center_idx + i] < center for i in range(1, n + 1))
    if not upflag_down:
        return False
    flags = [all(highs[center_idx - i] < center for i in range(1, n + 1))]
    for extra in range(1, 5):
        ok = highs[center_idx - 1] <= center
        for i in range(1, n + 1):
            idx = center_idx - (i + extra)
            if idx < 0 or highs[idx] >= center:
                ok = False
                break
        flags.append(ok)
    return any(flags)


def _down_fractal(lows: list[float], n: int) -> bool:
    if len(lows) < 2 * n + 1:
        return False
    center_idx = len(lows) - 1 - n
    center = lows[center_idx]
    downflag_down = all(lows[center_idx + i] > center for i in range(1, n + 1))
    if not downflag_down:
        return False
    flags = [all(lows[center_idx - i] > center for i in range(1, n + 1))]
    for extra in range(1, 5):
        ok = lows[center_idx - 1] >= center
        for i in range(1, n + 1):
            idx = center_idx - (i + extra)
            if idx < 0 or lows[idx] <= center:
                ok = False
                break
        flags.append(ok)
    return any(flags)


class WilliamsFractalEmaRsiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fractal_periods: PositiveInt = 2
    ema_a_length: PositiveInt = 20
    ema_b_length: PositiveInt = 50
    ema_c_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    long_take_profit_pct: PositiveFloat = 0.5
    short_take_profit_pct: PositiveFloat = 0.5
    long_stop_loss_pct: PositiveFloat = 3.1
    short_stop_loss_pct: PositiveFloat = 3.1
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class WilliamsFractalEmaRsiBracketFlip(Strategy):
    """Williams fractals with triple EMA stack, RSI slope filter, and percent brackets.

    FMZ index 3855 (Williams-Fractals-Dual-Direction-Trading-Strategy.md). Long when
    EMA20>EMA50/100, down fractal, ``low[2] > EMA100``, ``rsi[2] < rsi``; short symmetric
    with up fractal. ``strategy.exit`` limit/stop refreshed each bar from avg entry.
    Source ``period: 1h`` (``basePeriod: 15m`` unsupported) → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only when flat with nothing pending. The
    source percent stop from the actual average entry is the loss exit: a bracket hit
    cancels open orders and closes reduce-only through a latch that holds until actually
    flat with no pending orders. A net position without a strategy position record (for
    example after a restart) is closed through the same latch rather than left unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart guard.
    """

    def __init__(self, config: WilliamsFractalEmaRsiBracketFlipConfig) -> None:
        super().__init__(config)
        lengths = (config.ema_a_length, config.ema_b_length, config.ema_c_length)
        if not all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("EMA lengths must be strictly increasing")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for pct in (config.long_stop_loss_pct, config.short_stop_loss_pct):
            if not 0.1 <= pct < 100.0:
                raise ValueError("stop loss percent must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        n = int(config.fractal_periods)
        self._highs: deque[float] = deque(maxlen=n * 2 + 6)
        self._lows: deque[float] = deque(maxlen=n * 2 + 6)
        self._rsi_hist: deque[float] = deque(maxlen=4)
        self._ema_a = ExponentialMovingAverage(int(config.ema_a_length))
        self._ema_b = ExponentialMovingAverage(int(config.ema_b_length))
        self._ema_c = ExponentialMovingAverage(int(config.ema_c_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = False
        if in_position:
            if self._entry_price() is None:
                # Net position without a strategy record: exit rather than hold unprotected.
                exit_now = True
            else:
                self._refresh_brackets(is_long=is_long)
                exit_now = self._bracket_hit(high=high, low=low, long=is_long)

        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or exit_now:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if not self.portfolio.is_flat(self.config.instrument_id):
            return

        close = bar.close.as_double()
        if long_sig:
            self._enter(OrderSide.BUY, close)
            self._refresh_brackets(is_long=True)
        elif short_sig:
            self._enter(OrderSide.SELL, close)
            self._refresh_brackets(is_long=False)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ema_a.update_raw(close)
        self._ema_b.update_raw(close)
        self._ema_c.update_raw(close)
        self._rsi.update_raw(close)
        long_sig = short_sig = False
        if (
            trade
            and self._ema_a.initialized
            and self._ema_b.initialized
            and self._ema_c.initialized
            and self._rsi.initialized
            and len(self._lows) >= 3
            and len(self._highs) >= 3
            and len(self._rsi_hist) >= 2
        ):
            ema_a = float(self._ema_a.value)
            ema_b = float(self._ema_b.value)
            ema_c = float(self._ema_c.value)
            rsi = float(self._rsi.value)
            rsi_lag2 = self._rsi_hist[-2]
            low_lag2 = list(self._lows)[-3]
            high_lag2 = list(self._highs)[-3]
            n = int(self.config.fractal_periods)
            down_fractal = _down_fractal(list(self._lows), n)
            up_fractal = _up_fractal(list(self._highs), n)
            long_sig = (
                ema_a > ema_b
                and ema_a > ema_c
                and down_fractal
                and low_lag2 > ema_c
                and rsi_lag2 < rsi
            )
            short_sig = (
                ema_a < ema_b
                and ema_a < ema_c
                and up_fractal
                and high_lag2 < ema_c
                and rsi_lag2 > rsi
            )
        if self._rsi.initialized:
            self._rsi_hist.append(float(self._rsi.value))
        return long_sig, short_sig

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

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _refresh_brackets(self, *, is_long: bool) -> None:
        entry = self._entry_price()
        if entry is None or entry <= 0.0:
            return
        # Scale by 100 before dividing so exact percent boundaries are not missed.
        if is_long:
            tp = float(self.config.long_take_profit_pct)
            sl = float(self.config.long_stop_loss_pct)
            self._take_profit_price = entry * (100.0 + tp) / 100.0
            self._stop_price = entry * (100.0 - sl) / 100.0
        else:
            tp = float(self.config.short_take_profit_pct)
            sl = float(self.config.short_stop_loss_pct)
            self._take_profit_price = entry * (100.0 - tp) / 100.0
            self._stop_price = entry * (100.0 + sl) / 100.0

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._highs.clear()
        self._lows.clear()
        self._rsi_hist.clear()
        self._ema_a.reset()
        self._ema_b.reset()
        self._ema_c.reset()
        self._rsi.reset()
        self._clear_brackets()
        self._exit_pending = False
