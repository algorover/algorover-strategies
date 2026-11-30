from __future__ import annotations

from collections import deque
from datetime import datetime, timezone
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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pinbar-breakout-rr-bracket-flip"


class PinbarBreakoutRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    breakout_lookback: PositiveInt = 5
    risk_reward_ratio: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 0.093
    trailing_stop_enabled: bool = True
    news_filter_enabled: bool = True
    blocked_hours_utc: tuple[int, ...] = (13, 14)
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PinbarBreakoutRrBracketFlip(Strategy):
    """Pin bar or close breakout entries with RR bracket exits.

    FMZ index 5716. Long when bullish pin bar or close breaks above prior 5-bar
    close high; short symmetric. Optional UTC hour filter skips 13-14. Pine EUR
    10-pip stop (~0.093% at ~1.08) with 3:1 RR; trailing approximated by
    ratcheting stop halfway toward entry after partial favorable move. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The percent stop/target bracket fixed at the signal close is the
    loss exit; a hit cancels open orders and closes reduce-only, latching until flat
    with nothing pending. An open position without bracket state (for example after a
    restart) rebuilds the bracket from the actual average fill (``avg_px_open``).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket exit latch and restart bracket rebuild.
    """

    def __init__(self, config: PinbarBreakoutRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0 < config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be positive and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.breakout_lookback)
        self._closes: deque[float] = deque(maxlen=length + 1)
        self._stop_price = 0.0
        self._target_price = 0.0
        self._trail_armed = False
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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        bracket_hit = False
        if in_position and not self._exit_pending:
            avg = self._avg_px()
            if self._stop_price <= 0.0 or self._target_price <= 0.0:
                # Restart without bracket state: rebuild it from the actual average fill.
                if avg is None:
                    bracket_hit = True
                else:
                    self._set_bracket(avg, is_long=is_long)
            if not bracket_hit:
                if avg is not None:
                    self._maybe_trail(high, low, avg_px=avg, is_long=is_long)
                bracket_hit = self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or bracket_hit:
            self._trail_armed = False
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None:
            return
        allow_trade, long_sig, short_sig = signals
        if self._has_pending() or not allow_trade:
            return

        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        self._set_bracket(close, is_long=side == OrderSide.BUY)
        self._trail_armed = False
        self._enter(side, close)

    def _set_bracket(self, anchor: float, *, is_long: bool) -> None:
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        rr = float(self.config.risk_reward_ratio)
        if is_long:
            self._stop_price = anchor * (1.0 - sl_pct)
            self._target_price = anchor * (1.0 + sl_pct * rr)
        else:
            self._stop_price = anchor * (1.0 + sl_pct)
            self._target_price = anchor * (1.0 - sl_pct * rr)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._target_price = 0.0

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

    def _maybe_trail(self, high: float, low: float, *, avg_px: float, is_long: bool) -> None:
        if not self.config.trailing_stop_enabled:
            return
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        half = sl_pct / 2.0
        if is_long:
            if not self._trail_armed and high >= avg_px * (1.0 + half):
                self._trail_armed = True
                self._stop_price = max(self._stop_price, avg_px)
            elif self._trail_armed:
                self._stop_price = max(self._stop_price, avg_px)
        else:
            if not self._trail_armed and low <= avg_px * (1.0 - half):
                self._trail_armed = True
                self._stop_price = min(self._stop_price, avg_px)
            elif self._trail_armed:
                self._stop_price = min(self._stop_price, avg_px)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            if high >= self._target_price:
                return True
            return low <= self._stop_price
        if low <= self._target_price:
            return True
        return high >= self._stop_price

    def _allow_trade(self, ts_event: int) -> bool:
        if not self.config.news_filter_enabled:
            return True
        hour = datetime.fromtimestamp(ts_event / 1_000_000_000, tz=timezone.utc).hour
        return hour not in self.config.blocked_hours_utc

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        prior_closes = list(self._closes)
        self._closes.append(c)
        if len(self._closes) < int(self.config.breakout_lookback) + 1:
            return None
        if not trade:
            return None

        allow = self._allow_trade(bar.ts_event)
        body_up = c > o
        body_down = o > c
        upper_wick = h - c
        lower_wick = c - l
        bullish_pin = body_up and upper_wick > 2.0 * (c - o)
        bearish_pin = body_down and lower_wick > 2.0 * (o - c)
        prev_window = prior_closes[-int(self.config.breakout_lookback) :]
        bull_break = c > max(prev_window)
        bear_break = c < min(prev_window)
        long_sig = bullish_pin or bull_break
        short_sig = bearish_pin or bear_break
        return allow, long_sig, short_sig

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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

    def on_reset(self) -> None:
        self._closes.clear()
        self._trail_armed = False
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_bracket()
