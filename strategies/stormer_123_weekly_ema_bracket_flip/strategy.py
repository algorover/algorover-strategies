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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stormer-123-weekly-ema-bracket-flip"


class Stormer123WeeklyEmaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trend_bar_spec: str = "1-WEEK-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 8
    slow_ema_length: PositiveInt = 80
    entry_cancel_bars: PositiveInt = 3
    stop_entry_offset: PositiveFloat = 0.01
    allow_long: bool = True
    allow_short: bool = True
    inside_bar_only: bool = True
    warmup_days: PositiveInt = 600
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Stormer123WeeklyEmaBracketFlip(Strategy):
    """Stormer 123 inside-bar breakout with weekly EMA trend filter.

    FMZ index 5155 (Precise-Trend-Breakout-Trading-Strategy.md / J2S 123-Stormer).
    Daily signal bars with weekly EMA(8)/EMA(80) trend gate; buy-stop at signal high /
    sell-stop at signal low; bracket stop at 3-bar extreme plus offset and take-profit
    at range plus trigger. Pending stop cancels after ``entry_cancel_bars``. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; EMA ``timeframe: 1W`` → weekly bars.

    Changelog 2026-08-20: initial port.
    Changelog 2026-08-20 review: entry stop at signal high/low (offset applies to bracket SL only).

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``); at most one opening order per bar. A trigger
    against an open position closes it reduce-only first and opens only after
    ``on_position_closed`` proves the account flat with nothing pending. The source bracket
    stop/target is checked on completed bars; a hit, or a net position without bracket
    state (restart), cancels orders and latches reduce-only closes until flat with nothing
    pending.
    """

    def __init__(self, config: Stormer123WeeklyEmaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.trend_bar_type = BarType.from_str(f"{config.instrument_id}-{config.trend_bar_spec}")
        self._fast_ema = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._fast_ema_value: float | None = None
        self._slow_ema_value: float | None = None
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._pending_long_stop: float | None = None
        self._pending_short_stop: float | None = None
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._short_stop = 0.0
        self._short_tp = 0.0
        self._bars_since_long = 999
        self._bars_since_short = 999

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.trend_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.trend_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.trend_bar_type:
            self._update_weekly_ema(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.trend_bar_type:
            self._update_weekly_ema(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        cancel_after = int(self.config.entry_cancel_bars)

        if self._pending_long_stop is not None:
            self._bars_since_long += 1
        if self._pending_short_stop is not None:
            self._bars_since_short += 1

        hit = False
        if is_long:
            # No bracket state for a net long (e.g. restart): exit rather than hold unprotected.
            hit = self._long_stop <= 0.0 or low <= self._long_stop or (
                self._long_tp > 0.0 and high >= self._long_tp
            )
            if hit:
                self._clear_long()
        elif is_short:
            hit = self._short_stop <= 0.0 or high >= self._short_stop or (
                self._short_tp > 0.0 and low <= self._short_tp
            )
            if hit:
                self._clear_short()
        exiting = False
        if self._exit_pending or hit:
            exiting = self._latch_exit(in_position)
            is_long = is_short = False

        if self._bars_since_long >= cancel_after and self._pending_long_stop is not None:
            self._clear_long()
        if self._bars_since_short >= cancel_after and self._pending_short_stop is not None:
            self._clear_short()

        if signals is not None:
            if (
                self.config.allow_long
                and signals["long"]
                and not is_long
                and self._pending_long_stop is None
            ):
                self._pending_long_stop = float(signals["long_stop"])
                self._long_stop = signals["long_sl"]
                self._long_tp = signals["long_tp"]
                self._bars_since_long = 0
            if (
                self.config.allow_short
                and signals["short"]
                and not is_short
                and self._pending_short_stop is None
            ):
                self._pending_short_stop = float(signals["short_stop"])
                self._short_stop = signals["short_sl"]
                self._short_tp = signals["short_tp"]
                self._bars_since_short = 0

        if exiting or self._has_pending():
            return

        if (
            not is_long
            and self._pending_long_stop is not None
            and self._bars_since_long > 0
            and high >= self._pending_long_stop
        ):
            self._pending_long_stop = None
            self._open_or_reverse(OrderSide.BUY, close, reverse=is_short)
            return

        if (
            not is_short
            and self._pending_short_stop is not None
            and self._bars_since_short > 0
            and low <= self._pending_short_stop
        ):
            self._pending_short_stop = None
            self._open_or_reverse(OrderSide.SELL, close, reverse=is_long)

    def _open_or_reverse(self, side: OrderSide, close: float, *, reverse: bool) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            if side == OrderSide.BUY:
                self._clear_short()
            else:
                self._clear_long()
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_weekly_ema(self, close: float) -> None:
        self._fast_ema.update_raw(close)
        self._slow_ema.update_raw(close)
        if self._fast_ema.initialized:
            self._fast_ema_value = float(self._fast_ema.value)
        if self._slow_ema.initialized:
            self._slow_ema_value = float(self._slow_ema.value)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        h2 = self._highs[-2] if len(self._highs) >= 2 else None
        h1 = self._highs[-1] if self._highs else None
        l2 = self._lows[-2] if len(self._lows) >= 2 else None
        l1 = self._lows[-1] if self._lows else None

        self._highs.append(high)
        self._lows.append(low)

        if (
            h2 is None
            or h1 is None
            or l2 is None
            or l1 is None
            or self._fast_ema_value is None
            or self._slow_ema_value is None
        ):
            return None

        fast = self._fast_ema_value
        slow = self._slow_ema_value
        bullish = low > fast and l1 > fast and l2 > fast and low > slow and l1 > slow and l2 > slow
        bearish = high < fast and h1 < fast and h2 < fast and high < slow and h1 < slow and h2 < slow

        first_up = h2 > h1 and l2 > l1
        first_down = h2 < h1 and l2 < l1
        inside_third = high < h1 and low > l1

        if self.config.inside_bar_only:
            long_pat = first_up and inside_third
            short_pat = first_down and inside_third
        else:
            long_pat = first_up and low > l1
            short_pat = first_down and high < h1

        recent_high = max(h2, h1, high)
        recent_low = min(l2, l1, low)
        price_range = recent_high - recent_low

        if not trade:
            return None

        return {
            "long": bullish and long_pat,
            "short": bearish and short_pat,
            "long_stop": high,
            "long_sl": recent_low + float(self.config.stop_entry_offset),
            "long_tp": price_range + high,
            "short_stop": low,
            "short_sl": recent_high + float(self.config.stop_entry_offset),
            "short_tp": low - price_range,
        }

    def _clear_long(self) -> None:
        self._pending_long_stop = None
        self._long_stop = 0.0
        self._long_tp = 0.0
        self._bars_since_long = 999

    def _clear_short(self) -> None:
        self._pending_short_stop = None
        self._short_stop = 0.0
        self._short_tp = 0.0
        self._bars_since_short = 999

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.trend_bar_type)

    def on_reset(self) -> None:
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._fast_ema_value = None
        self._slow_ema_value = None
        self._highs.clear()
        self._lows.clear()
        self._clear_long()
        self._clear_short()
        self._exit_pending = False
        self._deferred_entry = None
