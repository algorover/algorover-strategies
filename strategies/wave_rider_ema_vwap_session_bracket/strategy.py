from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wave-rider-ema-vwap-session-bracket"


class WaveRiderEmaVwapSessionBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    session_start_hour: PositiveInt = 14
    session_end_hour: PositiveInt = 15
    eod_close_hour: PositiveInt = 15
    eod_close_minute: PositiveInt = 58
    risk_reward: PositiveFloat = 1.5
    break_even_at_rr: PositiveFloat = 1.0
    move_to_break_even: bool = False
    vwap_multiplier: PositiveFloat = 3.0
    trend_streak: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class WaveRiderEmaVwapSessionBracket(Strategy):
    """EMA pullback entries with VWAP filter, session gate, and EMA50 brackets.

    FMZ index 5444 (Trend-Tracking-Short-term-Trading-Strategy.md). Pine Wave
    Rider: long when EMA stack aligns, price pulls back between EMA20/EMA50,
    close reclaims EMA9, and close sits above VWAP upper band during the
    configured session; mirror short logic. Stop at EMA50 with RR-based take
    profit; optional break-even trail; end-of-day flat at 15:58 exchange time
    approximated in UTC. External ``request.security`` VWAP bands use local
    daily VWAP on the same instrument. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``.

    Review 2026-08-21: fix VWAP num/den ratio; require uptrend/downtrend on
    entries matching Pine ``strategy.entry`` gates.

    V3: opening size is managed ``order_fraction`` sizing under the Runtime exposure
    snapshot; bracket state is recorded only after an entry is submitted; the EMA50
    stop latches reduce-only closes until flat, and a position without bracket state
    (e.g. after a restart) is closed through the same latch; a take-profit close
    finishes before any new entry opens.
    """

    def __init__(self, config: WaveRiderEmaVwapSessionBracketConfig) -> None:
        super().__init__(config)
        if config.session_start_hour >= config.session_end_hour:
            raise ValueError("session_start_hour must be less than session_end_hour")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema9 = ExponentialMovingAverage(9)
        self._ema20 = ExponentialMovingAverage(20)
        self._ema50 = ExponentialMovingAverage(50)
        self._ema60 = ExponentialMovingAverage(60)
        self._above_streak: deque[bool] = deque(maxlen=int(config.trend_streak))
        self._below_streak: deque[bool] = deque(maxlen=int(config.trend_streak))
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._vwap_day: int | None = None
        self._vwap_num = 0.0
        self._vwap_den = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._break_even_price = 0.0
        self._entry_price = 0.0
        self._side: OrderSide | None = None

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
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)

        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if in_position and self.config.move_to_break_even and self._break_even_price > 0.0:
            if is_long and high >= self._break_even_price:
                self._stop_price = max(self._stop_price, self._entry_price)
            elif is_short and low <= self._break_even_price:
                self._stop_price = min(self._stop_price, self._entry_price)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = False
        if signals is None:
            return

        if self._has_pending():
            return

        if signals["eod_close"]:
            if is_long or is_short:
                # Bracket state is cleared in on_position_closed once actually flat.
                self.close_all_positions(trade_id, reduce_only=True)
            return

        closing = False
        if (is_long or is_short) and self._take_profit_hit(long=is_long, high=high, low=low):
            closing = True
            is_long = is_short = False

        close = signals["close"]
        entry = None
        flat = not is_long and not is_short
        if flat and signals["in_session"]:
            if signals["buy"] and signals["long_stack"] and signals["uptrend"]:
                entry = (OrderSide.BUY, close, float(signals["ema50"]))
            elif signals["sell"] and signals["short_stack"] and signals["downtrend"]:
                entry = (OrderSide.SELL, close, float(signals["ema50"]))
        if closing:
            # Close first; a new entry opens only once actually flat with nothing pending.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if entry is not None:
            self._enter_bracket(*entry)

    def _enter_bracket(self, side: OrderSide, close: float, stop: float) -> None:
        if side is OrderSide.BUY:
            risk = close - stop
            if risk <= 0.0:
                return
            wide = risk > float(self.instrument.price_increment) * 300.0 if self.instrument else risk > 3.0
            reward_mult = 1.0 if wide else float(self.config.risk_reward)
            take_profit = close + risk * reward_mult
            break_even = close + risk * float(self.config.break_even_at_rr)
        else:
            risk = stop - close
            if risk <= 0.0:
                return
            wide = risk > float(self.instrument.price_increment) * 300.0 if self.instrument else risk > 3.0
            reward_mult = 1.0 if wide else float(self.config.risk_reward)
            take_profit = close - risk * reward_mult
            break_even = close - risk * float(self.config.break_even_at_rr)
        if not self._enter(side, close):
            return
        self._stop_price = stop
        self._take_profit_price = take_profit
        self._break_even_price = break_even
        self._entry_price = close
        self._side = side

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_low = self._prev_low
        prev_high = self._prev_high

        self._ema9.update_raw(close)
        self._ema20.update_raw(close)
        self._ema50.update_raw(close)
        self._ema60.update_raw(close)
        self._update_vwap(bar)

        if not all(
            indicator.initialized
            for indicator in (self._ema9, self._ema20, self._ema50, self._ema60)
        ):
            self._prev_low = low
            self._prev_high = high
            return None

        ema9 = float(self._ema9.value)
        ema20 = float(self._ema20.value)
        ema50 = float(self._ema50.value)
        ema60 = float(self._ema60.value)
        self._above_streak.append(close > ema60)
        self._below_streak.append(close < ema60)
        streak = int(self.config.trend_streak)
        uptrend = len(self._above_streak) == streak and all(self._above_streak)
        downtrend = len(self._below_streak) == streak and all(self._below_streak)

        vwap = self._vwap_num / self._vwap_den if self._vwap_den > 0.0 else close
        band = 0.001 * float(self.config.vwap_multiplier)
        above_vwap = vwap * (1.0 + band)
        below_vwap = vwap * (1.0 - band)

        pullback_buy = low < ema20 and low > ema50 and close > ema9
        pullback_buy_prev = (
            prev_low is not None
            and prev_low < ema20
            and prev_low > ema50
            and close > ema9
        )
        buy = (
            pullback_buy and close > above_vwap
        ) or (
            pullback_buy_prev and close > above_vwap and uptrend
        )

        pullback_sell = high > ema20 and high < ema50 and close < ema9
        pullback_sell_prev = (
            prev_high is not None
            and prev_high > ema20
            and prev_high < ema50
            and close < ema9
        )
        sell = (
            pullback_sell and close < below_vwap
        ) or (
            pullback_sell_prev and close < below_vwap and downtrend
        )

        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        in_session = self.config.session_start_hour <= ts.hour < self.config.session_end_hour
        eod_close = ts.hour == self.config.eod_close_hour and ts.minute >= self.config.eod_close_minute

        self._prev_low = low
        self._prev_high = high

        if not trade:
            return None
        return {
            "close": close,
            "ema50": ema50,
            "buy": buy,
            "sell": sell,
            "long_stack": ema20 > ema50 and ema9 > ema20,
            "short_stack": ema20 < ema50 and ema9 < ema20,
            "uptrend": uptrend,
            "downtrend": downtrend,
            "in_session": in_session,
            "eod_close": eod_close,
        }

    def _update_vwap(self, bar: Bar) -> None:
        day = bar.ts_event // 86_400_000_000_000
        if self._vwap_day != day:
            self._vwap_day = day
            self._vwap_num = 0.0
            self._vwap_den = 0.0
        typical = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        volume = max(bar.volume.as_double(), 1e-12)
        self._vwap_num += typical * volume
        self._vwap_den += volume

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source EMA50 stop; a position without bracket state (e.g. restart) is exited."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0 or self._side is None:
            return True
        if is_long != (self._side is OrderSide.BUY):
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _take_profit_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        if long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._break_even_price = 0.0
        self._entry_price = 0.0
        self._side = None

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
                strategy_size_multiplier=strategy_size_multiplier,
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter_bracket(*entry)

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

    def _on_flat(self) -> None:
        """Clear per-position bracket state once the position is closed."""
        if self._is_flat():
            self._clear_brackets()

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema9.reset()
        self._ema20.reset()
        self._ema50.reset()
        self._ema60.reset()
        self._above_streak.clear()
        self._below_streak.clear()
        self._prev_low = self._prev_high = None
        self._vwap_day = None
        self._vwap_num = 0.0
        self._vwap_den = 0.0
        self._clear_brackets()
