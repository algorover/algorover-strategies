from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smma-candle-ema-exit-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class SmmaCandleEmaExitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_sma_period: PositiveInt = 200
    ema_period: PositiveInt = 2
    session_filter_enabled: bool = True
    session_timezone: str = "America/Chicago"
    session_start_hour: int = 8
    session_start_minute: int = 30
    session_end_hour: int = 12
    session_end_minute: int = 0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmmaCandleEmaExitFlip(Strategy):
    """SMMA200 candle-pattern entries with EMA2 versus SMMA200 exit closes.

    FMZ index 5416 (Multi-Timeframe-Smoothed-Moving-Average-Strategy-with-Candlestick-
    Pattern-Confirmation-for-Trend-Following.md). Pine uses ``ta.sma`` for the 200 line;
    long on engulfing or 3-line strike with ``ema2 > smma200``; short mirror; exit long
    on ``crossunder(ema2, smma200)``. Entries gated by Pine session filter
    (``America/Chicago`` 8:30–12:00, default on); exits remain 24/7. Source
    ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches (cancel
    orders, keep closing) until flat with nothing pending; a position without a strategy
    record is closed the same way.
    """

    def __init__(self, config: SmmaCandleEmaExitFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0 <= config.session_start_hour <= 23:
            raise ValueError("session_start_hour must be between 0 and 23")
        if not 0 <= config.session_end_hour <= 23:
            raise ValueError("session_end_hour must be between 0 and 23")
        if not 0 <= config.session_start_minute <= 59:
            raise ValueError("session_start_minute must be between 0 and 59")
        if not 0 <= config.session_end_minute <= 59:
            raise ValueError("session_end_minute must be between 0 and 59")
        ZoneInfo(config.session_timezone)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._opens: deque[float] = deque(maxlen=4)
        self._closes: deque[float] = deque(maxlen=4)
        self._trend = SimpleMovingAverage(int(config.trend_sma_period))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._prev_ema: float | None = None
        self._prev_trend: float | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._opens.append(open_px)
        self._closes.append(close)
        self._trend.update_raw(close)
        self._ema.update_raw(close)
        if not (self._trend.initialized and self._ema.initialized) or len(self._closes) < 4:
            return None

        ema_val = float(self._ema.value)
        trend_val = float(self._trend.value)
        c0, c1, c2, c3 = self._closes[-1], self._closes[-2], self._closes[-3], self._closes[-4]
        o0, o1, o2, o3 = self._opens[-1], self._opens[-2], self._opens[-3], self._opens[-4]

        bull_strike = c3 < o3 and c2 < o2 and c1 < o1 and c0 > o1
        bear_strike = c3 > o3 and c2 > o2 and c1 > o1 and c0 < o1
        bull_engulf = o0 <= c1 and o0 < o1 and c0 > o1
        bear_engulf = o0 >= c1 and o0 > o1 and c0 < o1

        session_ok = self._entry_session_ok(bar)
        long_cond = (bull_engulf or bull_strike) and ema_val > trend_val and session_ok
        short_cond = (bear_engulf or bear_strike) and ema_val < trend_val and session_ok

        exit_long = False
        exit_short = False
        if self._prev_ema is not None and self._prev_trend is not None:
            exit_long = _crossed_under(self._prev_ema, self._prev_trend, ema_val, trend_val)
            exit_short = _crossed_over(self._prev_ema, self._prev_trend, ema_val, trend_val)

        self._prev_ema = ema_val
        self._prev_trend = trend_val
        if not trade:
            return None
        return {
            "long": long_cond,
            "short": short_cond,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _entry_session_ok(self, bar: Bar) -> bool:
        if not self.config.session_filter_enabled:
            return True
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        local = ts.astimezone(ZoneInfo(self.config.session_timezone))
        start_min = self.config.session_start_hour * 60 + self.config.session_start_minute
        end_min = self.config.session_end_hour * 60 + self.config.session_end_minute
        cur_min = local.hour * 60 + local.minute
        return start_min <= cur_min <= end_min

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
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
        self._opens.clear()
        self._closes.clear()
        self._trend.reset()
        self._ema.reset()
        self._prev_ema = None
        self._prev_trend = None
        self._exit_pending = False
        self._deferred_entry = None
