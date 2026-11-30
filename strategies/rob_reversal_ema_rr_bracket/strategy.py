from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


STRATEGY_SLUG = "rob-reversal-ema-rr-bracket"


class RobReversalEmaRrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 8
    risk_reward_ratio: PositiveFloat = 1.0
    use_session_filter: bool = False
    session_start_minute: PositiveInt = 570
    session_end_minute: PositiveInt = 855
    flat_start_minute: PositiveInt = 915
    flat_end_minute: PositiveInt = 958
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 5


class RobReversalEmaRrBracket(Strategy):
    """Trader Rob candle reversal with EMA filter and RR brackets.

    FMZ index 4970 (短期趋势追踪反转策略Trend-Tracking-Reversal-Strategy.md).
    Executable Pine: EMA(8) trend filter plus two-bar reversal patterns; stop entries
    at signal high/low ± tick approximated as market on signal bar; RR-based TP/SL from
    pattern wicks. NQ session windows optional (default off for 24/7 crypto). Source
  ``basePeriod: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. A bracket hit
    cancels open orders and latches reduce-only closes until actually flat with nothing
    pending (no entry on that path). The wick-based stop cannot be rebuilt after a restart,
    so an open position without armed brackets is closed through the same latch.
    """

    def __init__(self, config: RobReversalEmaRrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=2)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_long_cancel_below_ema = False
        self._pending_short_cancel_above_ema = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Brackets missing while in position (e.g. after a restart): the wick stop is unknown.
        risk_hit = in_position and (
            self._stop_price <= 0.0 or self._bracket_hit(high=high, low=low, is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = False
            is_short = False
        if self._in_flat_window(bar):
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
            self.cancel_all_orders(self.config.instrument_id)
            self._advance(bar, trade=False)
            return
        buy_sig, sell_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        ema_val = float(self._ema.value) if self._ema.initialized else close
        if self._pending_long_cancel_below_ema and close < ema_val:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_long_cancel_below_ema = False
        if self._pending_short_cancel_above_ema and close > ema_val:
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_short_cancel_above_ema = False
        if self._has_pending():
            return
        if buy_sig and not is_long:
            entry = high + self._tick_size()
            sl = low - self._tick_size()
            if is_short:
                self._flip(OrderSide.BUY, close, entry, sl)
            else:
                self._open(OrderSide.BUY, close, entry, sl)
        elif sell_sig and not is_short:
            entry = low - self._tick_size()
            sl = high + self._tick_size()
            if is_long:
                self._flip(OrderSide.SELL, close, entry, sl)
            else:
                self._open(OrderSide.SELL, close, entry, sl)

    def _open(self, side: OrderSide, close: float, entry: float, sl: float) -> None:
        if side == OrderSide.BUY:
            self._arm_long_brackets(entry=entry, sl=sl)
            self._enter(OrderSide.BUY, close)
            self._pending_long_cancel_below_ema = True
        else:
            self._arm_short_brackets(entry=entry, sl=sl)
            self._enter(OrderSide.SELL, close)
            self._pending_short_cancel_above_ema = True

    def _flip(self, side: OrderSide, close: float, entry: float, sl: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._clear_brackets()
        self._deferred_entry = (side, close, entry, sl)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, entry, sl = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close, entry, sl)

    def _tick_size(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _in_session(self, bar: Bar) -> bool:
        if not self.config.use_session_filter:
            return True
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        minute = ts.hour * 60 + ts.minute
        return int(self.config.session_start_minute) <= minute <= int(self.config.session_end_minute)

    def _in_flat_window(self, bar: Bar) -> bool:
        if not self.config.use_session_filter:
            return False
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        minute = ts.hour * 60 + ts.minute
        return int(self.config.flat_start_minute) <= minute <= int(self.config.flat_end_minute)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._ema.update_raw(c)
        buy_sig = sell_sig = False
        if len(self._bars) == 1 and self._ema.initialized and self._in_session(bar):
            p_o, p_h, p_l, p_c = self._bars[0]
            ema_val = float(self._ema.value)
            sell_sig = (
                p_c > p_o and c < o and p_h < h and c < p_h and c > p_l and l > p_l and c < ema_val
            )
            buy_sig = (
                p_c < p_o and c > o and p_h > h and p_l > l and c < p_h and c > p_l and c > ema_val
            )
        self._bars.append((o, h, l, c))
        if not trade:
            return False, False
        return buy_sig, sell_sig

    def _arm_long_brackets(self, *, entry: float, sl: float) -> None:
        rr = float(self.config.risk_reward_ratio)
        risk = entry - sl
        tp = entry + rr * risk
        self._stop_price = sl
        self._take_profit_price = tp

    def _arm_short_brackets(self, *, entry: float, sl: float) -> None:
        rr = float(self.config.risk_reward_ratio)
        risk = sl - entry
        tp = entry - rr * risk
        self._stop_price = sl
        self._take_profit_price = tp

    def _bracket_hit(self, *, high: float, low: float, is_long: bool) -> bool:
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_long_cancel_below_ema = False
        self._pending_short_cancel_above_ema = False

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._bars.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
