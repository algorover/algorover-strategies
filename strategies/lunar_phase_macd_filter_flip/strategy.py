from __future__ import annotations

import math
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "lunar-phase-macd-filter-flip"
KNOWN_FULL_MOON_NS = 1_576_128_720_000_000_000  # 2019-12-12T05:12:00 UTC
MOON_CYCLE_DAYS = 29.5305882
DAY_NS = 86_400_000_000_000


def lunar_phase_value(ts_ns: int) -> float:
    days_since = (ts_ns - KNOWN_FULL_MOON_NS) / DAY_NS
    lunar_age = days_since % MOON_CYCLE_DAYS
    return (1.0 + math.cos(lunar_age / MOON_CYCLE_DAYS * 2.0 * math.pi)) / 2.0


class _Macd:
    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self.fast = ExponentialMovingAverage(fast)
        self.slow = ExponentialMovingAverage(slow)
        self.signal = ExponentialMovingAverage(signal)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update(self, close: float) -> tuple[float, float] | None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return None
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)
        if not self.signal.initialized:
            return None
        return self.line, float(self.signal.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


class LunarPhaseMacdFilterFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    long_phase_threshold: PositiveFloat = 0.51
    short_phase_threshold: PositiveFloat = 0.49
    stop_loss_pct: PositiveFloat = 0.01
    atr_length: PositiveInt = 21
    trail_atr_mult: PositiveFloat = 0.1
    max_drawdown_pct: PositiveFloat = 0.1
    volume_ma_length: PositiveInt = 7
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LunarPhaseMacdFilterFlip(Strategy):
    """Lunar phase value with volume/RSI/MACD/OBV filters and ATR trail.

    FMZ index 3463 (Lunar-Phase-Based-Bitcoin-Trading-Strategy.md). Executable
    Pine cos-based ``lunarPhase`` with long above 0.51 and short below 0.49,
    gated by volume above SMA, rising OBV, RSI band, and MACD vs signal; ATR
    trailing exit and percent stop; max drawdown flat. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. The lunar phase is computed deterministically from the
    bar timestamp (fixed reference full moon and synodic month; no external data).
    Pine ATR-scaled ``qty`` is replaced by managed capital-fraction sizing; year
    filters omitted (90-day backtest window).

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The source percent stop is checked
    against the actual average entry price (restart-safe; a net position without a
    strategy position record is closed). The drawdown halt reads portfolio equity
    (including open PnL) instead of the account balance. Every exit latches (cancel open
    orders, keep closing reduce-only) until actually flat with nothing pending.

    Changelog 2026-08-14: drawdown/trail/stop exits run before pending gate.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    portfolio-equity drawdown halt, restart-safe stop and exit latch.
    """

    def __init__(self, config: LunarPhaseMacdFilterFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.001, 1)")
        if not 0.001 <= config.max_drawdown_pct < 1.0:
            raise ValueError("max_drawdown_pct must be in [0.001, 1)")
        if float(config.long_phase_threshold) <= float(config.short_phase_threshold):
            raise ValueError("long_phase_threshold must exceed short_phase_threshold")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(12, 26, 9)
        self._atr = AverageTrueRange(int(config.atr_length))
        self._rsi = RelativeStrengthIndex(14, ma_type=MovingAverageType.WILDER)
        self._vol_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._obv = 0.0
        self._prev_obv = 0.0
        self._prev_close: float | None = None
        self._max_equity = 0.0
        self._stop_price = 0.0
        self._trail_distance = 0.0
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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if self._drawdown_exceeded():
            # Source max-drawdown flat: close and stay out while the drawdown persists.
            self._clear_trail()
            self._latch_exit(in_position)
            return

        stop_hit = False
        if in_position:
            self._update_trail(close, is_long)
            stop_hit = self._stop_hit(high, low, close, is_long=is_long)
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._clear_trail()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending() or signals is None:
            return

        long_cond, short_cond = signals
        if long_cond:
            if not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_cond:
            if not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_trail()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close
        if prev_close is not None:
            if close > prev_close:
                self._obv += volume
            elif close < prev_close:
                self._obv -= volume
        self._prev_close = close

        macd_vals = self._macd.update(close)
        self._atr.handle_bar(bar)
        self._rsi.handle_bar(bar)
        self._vol_ma.update_raw(volume)

        if (
            macd_vals is None
            or not self._atr.initialized
            or not self._rsi.initialized
            or not self._vol_ma.initialized
        ):
            self._prev_obv = self._obv
            return None
        if not trade:
            self._prev_obv = self._obv
            return None

        macd_line, signal_line = macd_vals
        phase = lunar_phase_value(bar.ts_event)
        vol_ma = float(self._vol_ma.value)
        rsi_val = float(self._rsi.value)
        long_th = float(self.config.long_phase_threshold)
        short_th = float(self.config.short_phase_threshold)

        long_cond = (
            phase > long_th
            and phase < 0.999
            and volume > vol_ma
            and self._obv > self._prev_obv
            and rsi_val < 70.0
            and macd_line > signal_line
        )
        short_cond = (
            phase < short_th
            and phase > 0.001
            and volume > vol_ma
            and self._obv < self._prev_obv
            and rsi_val > 30.0
            and macd_line < signal_line
        )
        self._prev_obv = self._obv
        return long_cond, short_cond

    def _set_trail(self, close: float, is_long: bool) -> None:
        atr = float(self._atr.value)
        trail = atr * float(self.config.trail_atr_mult)
        self._trail_distance = trail
        if is_long:
            self._stop_price = close - trail
        else:
            self._stop_price = close + trail

    def _update_trail(self, close: float, is_long: bool) -> None:
        if self._trail_distance <= 0.0:
            return
        if is_long:
            candidate = close - self._trail_distance
            if self._stop_price <= 0.0 or candidate > self._stop_price:
                self._stop_price = candidate
        else:
            candidate = close + self._trail_distance
            if self._stop_price <= 0.0 or candidate < self._stop_price:
                self._stop_price = candidate

    def _clear_trail(self) -> None:
        self._stop_price = 0.0
        self._trail_distance = 0.0

    def _stop_hit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        """Source ATR trail and percent stop; the percent stop uses the actual average fill."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record (e.g. after restart):
            # exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return (self._stop_price > 0.0 and low <= self._stop_price) or close < avg * (1.0 - pct)
        return (self._stop_price > 0.0 and high >= self._stop_price) or close > avg * (1.0 + pct)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

    def _drawdown_exceeded(self) -> bool:
        """Peak-to-current portfolio equity drawdown (no account balance read)."""
        assert self.instrument is not None
        equity_map = self.portfolio.equity(venue=self.config.instrument_id.venue)
        equity = equity_map.get(self.instrument.settlement_currency) if equity_map else None
        if equity is None:
            return False
        value = equity.as_double()
        self._max_equity = max(self._max_equity, value)
        if self._max_equity <= 0.0:
            return False
        drawdown = (self._max_equity - value) / self._max_equity
        return drawdown > float(self.config.max_drawdown_pct)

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
        self._set_trail(price, side == OrderSide.BUY)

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
        self._macd.reset()
        self._atr.reset()
        self._rsi.reset()
        self._vol_ma.reset()
        self._obv = 0.0
        self._prev_obv = 0.0
        self._prev_close = None
        self._max_equity = 0.0
        self._clear_trail()
        self._exit_pending = False
        self._deferred_entry = None
