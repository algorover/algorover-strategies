from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-stochrsi-daily-h4-stance"


class _MacdStochTrigger:
    """Pine ``f_macd_trigger`` AND ``f_srsi_trigger`` on one close series."""

    def __init__(
        self,
        *,
        macd_fast: int,
        macd_slow: int,
        macd_signal_smooth: int,
        rsi_length: int,
        stoch_length: int,
        stoch_smooth: int,
        stoch_signal_smooth: int,
    ) -> None:
        self._macd_fast = ExponentialMovingAverage(macd_fast)
        self._macd_slow = ExponentialMovingAverage(macd_slow)
        self._macd_signal_hist: deque[float] = deque(maxlen=macd_signal_smooth)
        self._rsi = RelativeStrengthIndex(rsi_length, ma_type=MovingAverageType.WILDER)
        self._rsi_hist: deque[float] = deque(maxlen=stoch_length + 2)
        self._stoch_hist: deque[float] = deque(maxlen=stoch_smooth)
        self._stoch_signal_hist: deque[float] = deque(maxlen=stoch_signal_smooth)
        self.trigger: bool | None = None

    def update(self, close: float) -> bool | None:
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not self._macd_fast.initialized or not self._macd_slow.initialized:
            self.trigger = None
            return None
        macd = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal_hist.append(macd)
        if len(self._macd_signal_hist) < self._macd_signal_hist.maxlen:
            self.trigger = None
            return None
        macd_signal = sum(self._macd_signal_hist) / len(self._macd_signal_hist)
        macd_ok = macd >= macd_signal

        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            self.trigger = None
            return None
        rsi = float(self._rsi.value) * 100.0
        self._rsi_hist.append(rsi)
        if len(self._rsi_hist) < self._rsi_hist.maxlen:
            self.trigger = None
            return None
        window = list(self._rsi_hist)
        lo, hi = min(window), max(window)
        raw_stoch = 0.0 if hi <= lo else 100.0 * (rsi - lo) / (hi - lo)
        self._stoch_hist.append(raw_stoch)
        if len(self._stoch_hist) < self._stoch_hist.maxlen:
            self.trigger = None
            return None
        stoch = sum(self._stoch_hist) / len(self._stoch_hist)
        self._stoch_signal_hist.append(stoch)
        if len(self._stoch_signal_hist) < self._stoch_signal_hist.maxlen:
            self.trigger = None
            return None
        stoch_signal = sum(self._stoch_signal_hist) / len(self._stoch_signal_hist)
        self.trigger = macd_ok and stoch >= stoch_signal
        return self.trigger

    def reset(self) -> None:
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal_hist.clear()
        self._rsi.reset()
        self._rsi_hist.clear()
        self._stoch_hist.clear()
        self._stoch_signal_hist.clear()
        self.trigger = None


class MacdStochrsiDailyH4StanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    h4_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal_smooth: PositiveInt = 9
    srsi_rsi_length: PositiveInt = 14
    srsi_stoch_length: PositiveInt = 14
    srsi_smooth: PositiveInt = 3
    srsi_signal_smooth: PositiveInt = 3
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdStochrsiDailyH4Stance(Strategy):
    """Daily and 4h MACD plus Stoch RSI dual-timeframe stance flip.

    FMZ index 3844 (Multifactor-Driven-Trend-Trading-Strategy.md). Executable Pine:
    ``security(..., D/240, macd_trigger and srsi_trigger)``; long when both true,
    short when both false; close legs when bias flips against the open side. Long/short
    per ``strategy.entry`` / ``strategy.close``. Source chart ``period: 1m`` with
    D+240 signals → execution on ``1-HOUR-LAST-EXTERNAL`` with native D and 4h feeds.
    ``order_fraction`` replaces Pine USD qty. NGAS symbol → BTC perp.

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip (or an entry on
    the bar that closed the old side) closes reduce-only first and opens only once flat
    with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed 1-hour bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: MacdStochrsiDailyH4StanceConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self.h4_bar_type = BarType.from_str(f"{config.instrument_id}-{config.h4_bar_spec}")
        common = dict(
            macd_fast=int(config.macd_fast),
            macd_slow=int(config.macd_slow),
            macd_signal_smooth=int(config.macd_signal_smooth),
            rsi_length=int(config.srsi_rsi_length),
            stoch_length=int(config.srsi_stoch_length),
            stoch_smooth=int(config.srsi_smooth),
            stoch_signal_smooth=int(config.srsi_signal_smooth),
        )
        self._daily = _MacdStochTrigger(**common)
        self._h4 = _MacdStochTrigger(**common)
        self._daily_trigger = False
        self._h4_trigger = False
        self._exit_pending = False
        self._deferred_entry = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (self.signal_bar_type, self.daily_bar_type, self.h4_bar_type):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._update_tf(self._daily, data)
        elif data.bar_type == self.h4_bar_type:
            self._update_tf(self._h4, data)
        elif data.bar_type == self.signal_bar_type:
            self._on_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._update_tf(self._daily, bar)
            return
        if bar.bar_type == self.h4_bar_type:
            self._update_tf(self._h4, bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        self._on_signal(bar, trade=True)

    def _update_tf(self, tracker: _MacdStochTrigger, bar: Bar) -> None:
        trigger = tracker.update(bar.close.as_double())
        if trigger is None:
            return
        if tracker is self._daily:
            self._daily_trigger = trigger
        else:
            self._h4_trigger = trigger

    def _on_signal(self, bar: Bar, *, trade: bool) -> None:
        if not trade:
            return
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        stance = self._stance()
        if stance is None or self._has_pending():
            return
        buy_open, sel_open, buy_close, sel_close = stance
        close = bar.close.as_double()

        closing = False
        if buy_close and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
            closing = True
        if sel_close and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False
            closing = True

        if buy_open and not is_long:
            self._open_or_defer(OrderSide.BUY, close, opposite=is_short, closing=closing)
        elif sel_open and not is_short:
            self._open_or_defer(OrderSide.SELL, close, opposite=is_long, closing=closing)

    def _stance(self) -> tuple[bool, bool, bool, bool] | None:
        """Return the source (buy_open, sel_open, buy_close, sel_close) flags."""
        if self._daily.trigger is None or self._h4.trigger is None:
            return None
        daily = self._daily_trigger
        h4 = self._h4_trigger
        buy_open = self.config.allow_long and daily and h4
        sel_open = self.config.allow_short and not daily and not h4
        buy_close = not self.config.allow_short and not daily and not h4
        sel_close = not self.config.allow_long and daily and h4
        return buy_open, sel_open, buy_close, sel_close

    def _open_or_defer(self, side: OrderSide, price: float, *, opposite: bool, closing: bool) -> None:
        """Open from flat; otherwise wait until the reduce-only close proves flat."""
        if opposite:
            self._reverse(side, price)
        elif closing:
            self._deferred_entry = (side, price)
        else:
            self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.daily_bar_type)
        self.unsubscribe_bars(self.h4_bar_type)

    def on_reset(self) -> None:
        self._daily.reset()
        self._h4.reset()
        self._daily_trigger = False
        self._h4_trigger = False
        self._exit_pending = False
        self._deferred_entry = None
