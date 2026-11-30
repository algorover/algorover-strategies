from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _bar_utc_parts(bar: Bar) -> tuple[int, int, datetime.date]:
    dt = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
    return dt.hour, dt.minute, dt.date()


STRATEGY_SLUG = "mtf-vwap-ema-rsi-trail-flip"


class MtfVwapEmaRsiTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_short_length: PositiveInt = 9
    ema_long_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    atr_length: PositiveInt = 14
    atr_normal_range_pct: PositiveFloat = 1.0
    trail_pct: PositiveFloat = 0.5
    trade_start_hour: PositiveInt = 10
    trade_start_minute: int = 0
    trade_end_hour: PositiveInt = 14
    trade_end_minute: int = 0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfVwapEmaRsiTrailFlip(Strategy):
    """HTF EMA trend with VWAP rebound / EMA cross entries and percent trail exit.

    FMZ index 4084 (Multi-Timeframe-Trend-Momentum-and-VWAP-Rebound-Crossover-Quantitative-
    Strategy.md). Executable Pine ``period: 1h``; ``request.security(..., "60", ...)`` HTF EMA
    trend;     session VWAP, RSI 50-70 / 30-50, ATR/close volatility cap, UTC trade window,
    noon supplement, and percent trailing stop. Source ``period: 1h`` → ``1-HOUR``.
    Review 2026-08-18: when HTF spec equals signal bar, ``on_bar`` must run signal logic
    after HTF update (same-bar early return skipped live entries).

    Managed runtime contract (Strategy Refactor V3): opening orders go only through the
    shared capital-fraction decision with the Runtime exposure snapshot. A reversal closes
    the opposite position reduce-only first and opens only once flat with nothing pending.
    The source percent trail from the entry close is kept as the loss exit; when that
    in-memory state is missing (for example after a restart) it is rebuilt from the actual
    average entry price, and a position without a strategy position record is closed
    through the exit latch (cancel open orders, keep closing until flat with nothing
    pending; no entry on that path).
    """

    def __init__(self, config: MtfVwapEmaRsiTrailFlipConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if not 0.01 <= config.trail_pct < 100.0:
            raise ValueError("trail_pct must be at least 0.01 and below 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_bar_spec)
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._htf_ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._htf_ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_ema_short: float | None = None
        self._prev_ema_long: float | None = None
        self._prev_close: float | None = None
        self._prev_vwap: float | None = None
        self._lows: deque[float] = deque(maxlen=2)
        self._highs: deque[float] = deque(maxlen=2)
        self._session_date: datetime.date | None = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._signals_today = 0
        self._signal_date: datetime.date | None = None
        self._entry_price = 0.0
        self._trail_stop = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type:
            self._advance_htf(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type:
            self._advance_htf(bar)
            if self.htf_bar_type != self.signal_bar_type:
                return
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending and self._latch_exit(self._is_in_position()):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if not self._restore_trail(is_long):
                # Net position without a strategy position record: exit, never hold unprotected.
                self._latch_exit(True)
                return
            if self._manage_trail(long=is_long, high=high, low=low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                self._trail_stop = 0.0
                is_long = is_short = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            self._reverse_to(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._reverse_to(OrderSide.SELL, close)

    def _restore_trail(self, is_long: bool) -> bool:
        """Rebuild a lost trail (restart) from the actual average entry; False without a record."""
        if self._entry_price > 0.0:
            return True
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            return False
        self._set_trail(float(positions[0].avg_px_open), long=is_long)
        return True

    def _set_trail(self, entry: float, *, long: bool) -> None:
        trail = float(self.config.trail_pct) / 100.0
        self._entry_price = entry
        self._trail_stop = entry * (1.0 - trail) if long else entry * (1.0 + trail)

    def _advance_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self._htf_ema_short.update_raw(close)
        self._htf_ema_long.update_raw(close)

    def _htf_bull(self) -> bool:
        return (
            self._htf_ema_short.initialized
            and self._htf_ema_long.initialized
            and float(self._htf_ema_short.value) > float(self._htf_ema_long.value)
        )

    def _htf_bear(self) -> bool:
        return (
            self._htf_ema_short.initialized
            and self._htf_ema_long.initialized
            and float(self._htf_ema_short.value) < float(self._htf_ema_long.value)
        )

    def _in_trade_window(self, hour: int, minute: int) -> bool:
        cfg = self.config
        if hour < int(cfg.trade_start_hour) or hour > int(cfg.trade_end_hour):
            return False
        if minute < int(cfg.trade_start_minute):
            return False
        if hour == int(cfg.trade_end_hour) and minute >= int(cfg.trade_end_minute):
            return False
        return True

    def _update_vwap(self, bar: Bar, close: float) -> None:
        _, _, bar_date = _bar_utc_parts(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        hlc3 = (bar.high.as_double() + bar.low.as_double() + close) / 3.0
        vol = bar.volume.as_double()
        self._session_pv += hlc3 * vol
        self._session_volume += vol
        self._vwap = self._session_pv / self._session_volume if self._session_volume > 0.0 else close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        hour, minute, bar_date = _bar_utc_parts(bar)

        if self._signal_date != bar_date:
            self._signal_date = bar_date
            self._signals_today = 0

        prev_ema_short = self._prev_ema_short
        prev_ema_long = self._prev_ema_long
        prev_close = self._prev_close
        prev_vwap = self._prev_vwap

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._update_vwap(bar, close)
        self._lows.append(low)
        self._highs.append(high)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and prev_ema_short is not None
            and prev_ema_long is not None
            and prev_close is not None
            and prev_vwap is not None
            and self._vwap > 0.0
        ):
            ema_short = float(self._ema_short.value)
            ema_long = float(self._ema_long.value)
            rsi_val = float(self._rsi.value)
            price_range = float(self._atr.value) / close * 100.0 if close > 0.0 else 999.0
            normal_vol = price_range <= float(self.config.atr_normal_range_pct)
            in_window = self._in_trade_window(hour, minute)
            bull = self._htf_bull()
            bear = self._htf_bear()

            ema_up = _crossed_over(prev_ema_short, prev_ema_long, ema_short, ema_long) and bull
            ema_dn = _crossed_under(prev_ema_short, prev_ema_long, ema_short, ema_long) and bear
            vwap_up = (
                _crossed_over(prev_close, prev_vwap, close, self._vwap)
                and len(self._lows) >= 2
                and min(self._lows) < self._vwap
                and bull
                and rsi_val > 50.0
            )
            vwap_dn = (
                _crossed_under(prev_close, prev_vwap, close, self._vwap)
                and len(self._highs) >= 2
                and max(self._highs) > self._vwap
                and bear
                and rsi_val < 50.0
            )
            long_sig = (ema_up or vwap_up) and normal_vol and 50.0 < rsi_val < 70.0 and in_window
            short_sig = (ema_dn or vwap_dn) and normal_vol and 30.0 < rsi_val < 50.0 and in_window

            if long_sig or short_sig:
                self._signals_today += 1

            if (
                self._signals_today == 0
                and hour == 12
                and minute == 0
                and in_window
            ):
                long_sig = close > self._vwap and bull and rsi_val > 50.0 and normal_vol
                short_sig = close < self._vwap and bear and rsi_val < 50.0 and normal_vol

        self._prev_ema_short = float(self._ema_short.value) if self._ema_short.initialized else None
        self._prev_ema_long = float(self._ema_long.value) if self._ema_long.initialized else None
        self._prev_close = close
        self._prev_vwap = self._vwap
        return long_sig, short_sig

    def _manage_trail(self, *, long: bool, high: float, low: float) -> bool:
        if self._entry_price <= 0.0:
            return False
        trail = float(self.config.trail_pct) / 100.0
        if long:
            self._trail_stop = max(
                self._trail_stop,
                self._entry_price - (high - self._entry_price) * trail,
            )
            if low <= self._trail_stop:
                return True
        else:
            self._trail_stop = min(
                self._trail_stop,
                self._entry_price + (self._entry_price - low) * trail,
            )
            if high >= self._trail_stop:
                return True
        return False

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._entry_price = 0.0
        self._trail_stop = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _reverse_to(self, side: OrderSide, price: float) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        # Source trail anchors at the signal close of the entry bar.
        self._set_trail(price, long=side == OrderSide.BUY)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity


    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._ema_short.reset()
        self._ema_long.reset()
        self._htf_ema_short.reset()
        self._htf_ema_long.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_ema_short = None
        self._prev_ema_long = None
        self._prev_close = None
        self._prev_vwap = None
        self._lows.clear()
        self._highs.clear()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._vwap = 0.0
        self._signals_today = 0
        self._signal_date = None
        self._entry_price = 0.0
        self._trail_stop = 0.0
