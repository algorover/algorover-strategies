from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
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


STRATEGY_SLUG = "ema-pattern-atr-adaptive-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


def _hammer(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    return (
        close > open_
        and (high - close) / span > 0.6
        and (open_ - low) / span < 0.2
    )


def _shooting_star(open_: float, high: float, low: float, close: float) -> bool:
    span = high - low
    if span <= 0.0:
        return False
    return (
        close < open_
        and (high - open_) / span > 0.6
        and (close - low) / span < 0.2
    )


class EmaPatternAtrAdaptiveBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 5
    ema_long_length: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    atr_sma_length: PositiveInt = 50
    volume_ma_length: PositiveInt = 20
    rsi_length: PositiveInt = 14
    rsi_buy_ceiling: PositiveFloat = 70.0
    rsi_sell_floor: PositiveFloat = 30.0
    max_loss_per_trade_pct: PositiveFloat = 0.01
    daily_loss_limit_pct: PositiveFloat = 0.03
    breakeven_atr_mult: PositiveFloat = 1.5
    breakeven_delay_bars: PositiveInt = 5
    partial_atr_mult: PositiveFloat = 1.5
    trail_atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaPatternAtrAdaptiveBracketFlip(Strategy):
    """EMA stack with candle patterns and adaptive ATR brackets.

    FMZ index 4268 (Multi-Indicator-Dynamic-Adaptive-Position-Sizing-with-ATR-Volatility-Strategy.md).
    Long on bullish engulfing or hammer with bullish EMA stack, volume above SMA20 and
    RSI below 70; short on bearish engulfing or shooting star with bearish stack and
    RSI above 30. Adaptive ATR multiplier, slippage offset, partial profit, breakeven,
    trailing and daily loss cap per Pine. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.
    Review 2026-08-19: hook daily loss via ``on_position_closed`` realized PnL.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``account_exposure_snapshot``). An opposite signal closes the
    open position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. Stop, take-profit, breakeven, trailing
    and daily-loss exits cancel open orders and latch reduce-only closing until flat with
    nothing pending (no same-bar re-entry). A position without recorded bracket state
    (restart) gets its stop rebuilt from ``avg_px_open`` with ``max_loss_per_trade_pct``
    and its ATR brackets from the current ATR; without an ATR value it is closed.
    Partial profit closes half the actual position reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 Runtime exposure snapshot sizing,
    measured envelope, close-then-open flip, exit latch and restart stop rebuild.
    """

    def __init__(self, config: EmaPatternAtrAdaptiveBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.max_loss_per_trade_pct < 1.0:
            raise ValueError("max_loss_per_trade_pct must be at least 0.0001 and below 1")
        if not 0.0001 <= config.daily_loss_limit_pct < 1.0:
            raise ValueError("daily_loss_limit_pct must be at least 0.0001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._volume_ma = SimpleMovingAverage(int(config.volume_ma_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_history: deque[float] = deque(maxlen=int(config.atr_sma_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._bar_index = 0
        self._entry_price = 0.0
        self._entry_bar = -1
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_offset = 0.0
        self._partial_done = False
        self._session_date = None
        self._daily_pnl = 0.0
        self._daily_loss_halt = False
        self._starting_balance = float(config.initial_capital)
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._daily_pnl += event.realized_pnl.as_double()
        if self._daily_pnl < -self._starting_balance * float(self.config.daily_loss_limit_pct):
            self._daily_loss_halt = True
        self._clear_position_state()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._daily_loss_halt or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._roll_session(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._daily_loss_halt or self._daily_pnl < -self._starting_balance * float(
            self.config.daily_loss_limit_pct
        ):
            self._daily_loss_halt = True
            self._latch_exit(in_position)
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        exit_hit = False
        if in_position and not self._exit_pending:
            if self._entry_price <= 0.0 and not self._rebuild_state(is_long):
                exit_hit = True
            elif is_long:
                exit_hit = self._manage_long(high, low, close, trade_id)
            else:
                exit_hit = self._manage_short(high, low, close, trade_id)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        if side == OrderSide.BUY:
            self._open_long(close)
        else:
            self._open_short(close)

    def _rebuild_state(self, is_long: bool) -> bool:
        """Rebuild bracket state for a position without recorded state (e.g. restart).

        Returns False when the state cannot be rebuilt safely; the caller then exits.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr_val = self._atr.value
        if not positions or atr_val is None:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        mult = self._adaptive_multiplier(atr_val)
        loss = entry * float(self.config.max_loss_per_trade_pct)
        self._entry_price = entry
        self._entry_bar = self._bar_index
        self._partial_done = False
        self._trail_offset = atr_val * float(self.config.trail_atr_mult)
        if is_long:
            self._trail_peak = entry
            self._stop_price = entry - loss
            self._take_profit_price = entry + atr_val * mult * 3.0
        else:
            self._trail_floor = entry
            self._stop_price = entry + loss
            self._take_profit_price = entry - atr_val * mult * 3.0
        return True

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

    def _roll_session(self, bar: Bar) -> None:
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._daily_pnl = 0.0
            self._daily_loss_halt = False

    def _adaptive_multiplier(self, atr_val: float) -> float:
        if len(self._atr_history) < self._atr_history.maxlen:
            return float(self.config.atr_multiplier)
        atr_sma = sum(self._atr_history) / len(self._atr_history)
        if atr_sma <= 0.0:
            return float(self.config.atr_multiplier)
        ratio = (atr_val - atr_sma) / atr_sma
        return float(self.config.atr_multiplier) + ratio * 0.5

    def _dynamic_slippage(self, atr_val: float) -> float:
        return max(5.0, atr_val * 0.5)

    def _open_long(self, close: float) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            return
        mult = self._adaptive_multiplier(atr_val)
        slip = self._dynamic_slippage(atr_val)
        self._entry_price = close
        self._entry_bar = self._bar_index
        self._partial_done = False
        self._trail_peak = close
        self._trail_offset = atr_val * float(self.config.trail_atr_mult)
        self._stop_price = close - atr_val * mult - slip
        max_loss = close * float(self.config.max_loss_per_trade_pct)
        self._stop_price = max(self._stop_price, close - max_loss - slip)
        self._take_profit_price = close + atr_val * mult * 3.0 + slip
        if not self._enter(OrderSide.BUY, close):
            self._clear_position_state()

    def _open_short(self, close: float) -> None:
        atr_val = self._atr.value
        if atr_val is None:
            return
        mult = self._adaptive_multiplier(atr_val)
        slip = self._dynamic_slippage(atr_val)
        self._entry_price = close
        self._entry_bar = self._bar_index
        self._partial_done = False
        self._trail_floor = close
        self._trail_offset = atr_val * float(self.config.trail_atr_mult)
        self._stop_price = close + atr_val * mult + slip
        max_loss = close * float(self.config.max_loss_per_trade_pct)
        self._stop_price = min(self._stop_price, close + max_loss + slip)
        self._take_profit_price = close - atr_val * mult * 3.0 - slip
        if not self._enter(OrderSide.SELL, close):
            self._clear_position_state()

    def _manage_long(self, high: float, low: float, close: float, trade_id: InstrumentId) -> bool:
        atr_val = self._atr.value or 0.0
        entry = self._entry_price
        if entry <= 0.0:
            entry = close
        self._trail_peak = max(self._trail_peak, high)
        trail_stop = self._trail_peak - self._trail_offset
        stop = max(self._stop_price, trail_stop)
        if (
            self._bar_index > self._entry_bar + int(self.config.breakeven_delay_bars)
            and close > entry + atr_val * float(self.config.breakeven_atr_mult)
        ):
            stop = max(stop, entry)
        if low <= stop or high >= self._take_profit_price:
            return True
        if (
            not self._partial_done
            and close > entry + atr_val * float(self.config.partial_atr_mult)
        ):
            self._partial_close(trade_id, OrderSide.SELL)
            self._partial_done = True
        return False

    def _manage_short(self, high: float, low: float, close: float, trade_id: InstrumentId) -> bool:
        atr_val = self._atr.value or 0.0
        entry = self._entry_price
        if entry <= 0.0:
            entry = close
        self._trail_floor = min(self._trail_floor, low)
        trail_stop = self._trail_floor + self._trail_offset
        stop = min(self._stop_price, trail_stop)
        if (
            self._bar_index > self._entry_bar + int(self.config.breakeven_delay_bars)
            and close < entry - atr_val * float(self.config.breakeven_atr_mult)
        ):
            stop = min(stop, entry)
        if high >= stop or low <= self._take_profit_price:
            return True
        if (
            not self._partial_done
            and close < entry - atr_val * float(self.config.partial_atr_mult)
        ):
            self._partial_close(trade_id, OrderSide.BUY)
            self._partial_done = True
        return False

    def _partial_close(self, trade_id: InstrumentId, side: OrderSide) -> None:
        positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        if not positions:
            return
        position = positions[0]
        qty = position.quantity.as_double() / 2.0
        if qty <= 0.0:
            return
        try:
            quantity = self.instrument.make_qty(qty, round_down=True)
        except (ValueError, AttributeError):
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=trade_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _clear_position_state(self) -> None:
        self._entry_price = 0.0
        self._entry_bar = -1
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._trail_offset = 0.0
        self._partial_done = False

    def _patterns(self, open_: float, high: float, low: float, close: float) -> tuple[bool, bool]:
        if self._prev_open is None or self._prev_close is None:
            return False, False
        prev_open = self._prev_open
        prev_close = self._prev_close
        bullish_engulfing = (
            prev_close < prev_open
            and close > open_
            and close > prev_open
            and close > prev_close
        )
        bearish_engulfing = (
            prev_open > prev_close
            and open_ > close
            and open_ > prev_open
            and close < prev_close
        )
        return (
            bullish_engulfing or _hammer(open_, high, low, close),
            bearish_engulfing or _shooting_star(open_, high, low, close),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._volume_ma.update_raw(volume)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_history.append(atr_val)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._volume_ma.initialized
            and atr_val is not None
        ):
            self._prev_open = open_
            self._prev_close = close
            self._bar_index += 1
            return None
        short_ema = float(self._ema_short.value)
        long_ema = float(self._ema_long.value)
        rsi_val = float(self._rsi.value) * 100.0
        vol_ok = volume > float(self._volume_ma.value)
        bull_pat, bear_pat = self._patterns(open_, high, low, close)
        buy_sig = (
            bull_pat
            and close > short_ema
            and short_ema > long_ema
            and vol_ok
            and rsi_val < float(self.config.rsi_buy_ceiling)
        )
        sell_sig = (
            bear_pat
            and close < short_ema
            and short_ema < long_ema
            and vol_ok
            and rsi_val > float(self.config.rsi_sell_floor)
        )
        self._prev_open = open_
        self._prev_close = close
        self._bar_index += 1
        if not trade:
            return buy_sig, sell_sig
        return buy_sig, sell_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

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
        self._ema_short.reset()
        self._ema_long.reset()
        self._rsi.reset()
        self._volume_ma.reset()
        self._atr_history.clear()
        self._prev_open = None
        self._prev_close = None
        self._bar_index = 0
        self._clear_position_state()
        self._session_date = None
        self._daily_pnl = 0.0
        self._daily_loss_halt = False
        self._exit_pending = False
        self._deferred_entry = None
