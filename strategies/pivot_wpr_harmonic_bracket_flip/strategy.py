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


STRATEGY_SLUG = "pivot-wpr-harmonic-bracket-flip"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        ph = highs[center] if highs[center] >= max(highs[:center] + highs[center + 1 :]) else None
        pl = lows[center] if lows[center] <= min(lows[:center] + lows[center + 1 :]) else None
        return ph, pl

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class PivotWprHarmonicBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pattern_length: PositiveInt = 5
    wpr_length: PositiveInt = 14
    wpr_overbought: float = -20.0
    wpr_oversold: float = -80.0
    risk_reward_multiplier: PositiveFloat = 0.618
    stop_loss_buffer_pct: PositiveFloat = 0.005
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class PivotWprHarmonicBracketFlip(Strategy):
    """Simplified harmonic pivot entries with Williams %R bracket exits.

    FMZ index 5315 (谐波模式与威廉指标结合的多时间周期交易策略). Pine long when
    ``pivotlow`` confirms and ``close > lowest(close, patternLength)`` with
    ``wpr < -80``; short mirrors on ``pivothigh``. Bracket stop from signal-bar
    low/high buffer and take-profit at ``close * (1 ± riskRewardMultiplier)``.
    Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens (and arms its bracket) only in ``on_position_closed`` once flat with nothing
    pending. The entry-frozen signal-bar stop is the loss exit; a position without a
    matching bracket (e.g. after a restart, where the signal-bar extreme cannot be rebuilt
    from a preset distance) or without a strategy position record is closed. Bracket and
    unprotected exits cancel open orders and latch reduce-only closes until flat with
    nothing pending, with no entry on that bar.
    """

    def __init__(self, config: PivotWprHarmonicBracketFlipConfig) -> None:
        super().__init__(config)
        if not -100.0 <= config.wpr_oversold < config.wpr_overbought <= 0.0:
            raise ValueError("Williams %R bands must satisfy -100 <= oversold < overbought <= 0")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_buffer_pct < 1.0:
            raise ValueError("stop_loss_buffer_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.pattern_length)
        self._pivots = _PivotTracker(period, period)
        wpr_len = int(config.wpr_length)
        self._wpr_highs: deque[float] = deque(maxlen=wpr_len)
        self._wpr_lows: deque[float] = deque(maxlen=wpr_len)
        self._closes: deque[float] = deque(maxlen=period)
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        unprotected = in_position and not self._bracket_matches(is_long)
        if self._exit_pending or unprotected:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        hit = False
        if is_long:
            hit = low <= self._stop_price or high >= self._take_profit
        elif is_short:
            hit = high >= self._stop_price or low <= self._take_profit
        if hit:
            self._latch_exit(True)
            return

        if signals is None or self._has_pending():
            return

        if signals["long"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, signals["close"], signals["signal_low"])
            else:
                self._open_long(signals["close"], signals["signal_low"])
        elif signals["short"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, signals["close"], signals["signal_high"])
            else:
                self._open_short(signals["close"], signals["signal_high"])

    def _williams_r(self, close: float) -> float | None:
        if len(self._wpr_highs) < int(self.config.wpr_length):
            return None
        highest = max(self._wpr_highs)
        lowest = min(self._wpr_lows)
        price_range = highest - lowest
        if price_range == 0.0:
            return None
        return -100.0 * (highest - close) / price_range

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._wpr_highs.append(high)
        self._wpr_lows.append(low)
        self._closes.append(close)
        pivot_high, pivot_low = self._pivots.update(high, low)
        wpr = self._williams_r(close)
        period = int(self.config.pattern_length)
        if wpr is None or len(self._closes) < period:
            return None

        lowest_close = min(self._closes)
        highest_close = max(self._closes)
        bullish = pivot_low is not None and close > lowest_close
        bearish = pivot_high is not None and close < highest_close
        long_sig = bullish and wpr < float(self.config.wpr_oversold)
        short_sig = bearish and wpr > float(self.config.wpr_overbought)
        if not trade:
            return None
        return {
            "long": long_sig,
            "short": short_sig,
            "close": close,
            "signal_low": low,
            "signal_high": high,
        }

    def _open_long(self, entry: float, signal_low: float) -> bool:
        qty = self._qty(entry)
        if qty is None:
            return False
        buffer = float(self.config.stop_loss_buffer_pct)
        mult = float(self.config.risk_reward_multiplier)
        self._stop_price = signal_low * (1.0 - buffer)
        self._take_profit = entry * (1.0 + mult)
        self._bracket_long = True
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        return True

    def _open_short(self, entry: float, signal_high: float) -> bool:
        qty = self._qty(entry)
        if qty is None:
            return False
        buffer = float(self.config.stop_loss_buffer_pct)
        mult = float(self.config.risk_reward_multiplier)
        self._stop_price = signal_high * (1.0 + buffer)
        self._take_profit = entry * (1.0 - mult)
        self._bracket_long = False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
            ),
        )
        return True

    def _bracket_matches(self, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return bool(
            positions
            and self._stop_price > 0.0
            and self._take_profit > 0.0
            and self._bracket_long == is_long
        )

    def _flip(self, side: OrderSide, price: float, extreme: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_bracket()
        self._deferred_entry = (side, price, extreme)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, price, extreme = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        if side == OrderSide.BUY:
            self._open_long(price, extreme)
        else:
            self._open_short(price, extreme)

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
        self._clear_bracket()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._wpr_highs.clear()
        self._wpr_lows.clear()
        self._closes.clear()
        self._clear_bracket()
        self._bracket_long = False
        self._exit_pending = False
        self._deferred_entry = None
