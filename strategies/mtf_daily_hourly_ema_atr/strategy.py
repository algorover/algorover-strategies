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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "mtf-daily-hourly-ema-atr"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


class MtfDailyHourlyEmaAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    hourly_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    fast_ema_length: PositiveInt = 20
    slow_ema_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_profit_mult: PositiveFloat = 3.0
    short_cap_highest_length: PositiveInt = 14
    short_cap_ratio: PositiveFloat = 0.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfDailyHourlyEmaAtr(Strategy):
    """Daily and hourly EMA alignment with ATR bracket exits.

    FMZ index 3170 — An-Advanced-Dual-Timeframe-Trend-Tracking-Strategy-for-a-Hot-Stock.md.
    Executable Pine: daily EMA20/EMA50 and ``request.security(..., \"60\", ...)`` hourly
    EMA20/EMA50 must align bullish/bearish for entries. ATR(14)*1.5 stop and *3 take
    profit from entry close. Short entries capped by ``shortTradeCount < 0.5 *
    ta.highest(close, 14)``. Pine ``year == 2023`` filter omitted for perpetual crypto.
    Bar TF: chart ``period: 1d`` with native ``1-HOUR`` feed. ``notional_fraction``
    replaces Pine equity-percent qty.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR bracket is armed when the entry is submitted; a bracket
    hit cancels open orders and closes reduce-only, latching until flat with nothing
    pending. After a restart the bracket is rebuilt from ``avg_px_open`` with the current
    ATR; if it cannot be rebuilt, or the net position has no strategy record, the
    position is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    bracket restore and exit latch.
    """

    def __init__(self, config: MtfDailyHourlyEmaAtrConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.atr_stop_mult < 0.01:
            raise ValueError("atr_stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.hourly_bar_type = _derive_bar_type(config.instrument_id, config.hourly_bar_spec)
        self._daily_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._daily_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._hourly_fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._hourly_slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._closes: deque[float] = deque(maxlen=int(config.short_cap_highest_length))
        self._hourly_bullish = False
        self._hourly_bearish = False
        self._short_trade_count = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.hourly_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.hourly_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_daily(data, trade=False)
        elif data.bar_type == self.hourly_bar_type:
            self._advance_hourly(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.hourly_bar_type:
            self._advance_hourly(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        buy_sig, sell_sig = self._advance_daily(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and self._stop_price <= 0.0:
            # Restart: rebuild the ATR bracket from the actual average fill.
            self._restore_brackets(is_long=is_long)
        risk_exit = in_position and self._risk_exit(high, low, is_long=is_long)
        if self._exit_pending or risk_exit:
            self._stop_price = self._take_profit_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        atr = float(self._atr.value) if self._atr.initialized else None
        if atr is None or atr <= 0.0:
            return

        side = None
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            cap = float(self.config.short_cap_ratio) * max(self._closes, default=close)
            if self._short_trade_count >= cap:
                return
            side = OrderSide.SELL
            self._short_trade_count += 1
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self._stop_price = self._take_profit_price = 0.0
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance_daily(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._closes.append(close)
        self._daily_fast.update_raw(close)
        self._daily_slow.update_raw(close)
        self._atr.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if not trade:
            return False, False
        if not self._daily_fast.initialized or not self._daily_slow.initialized:
            return False, False
        daily_bull = float(self._daily_fast.value) > float(self._daily_slow.value)
        daily_bear = float(self._daily_fast.value) < float(self._daily_slow.value)
        buy_sig = daily_bull and self._hourly_bullish
        sell_sig = daily_bear and self._hourly_bearish
        return buy_sig, sell_sig

    def _advance_hourly(self, close: float) -> None:
        self._hourly_fast.update_raw(close)
        self._hourly_slow.update_raw(close)
        if self._hourly_fast.initialized and self._hourly_slow.initialized:
            self._hourly_bullish = float(self._hourly_fast.value) > float(self._hourly_slow.value)
            self._hourly_bearish = float(self._hourly_fast.value) < float(self._hourly_slow.value)

    def _arm_brackets(self, side: OrderSide, anchor: float) -> bool:
        """ATR stop / take-profit from ``anchor`` (entry close, or avg_px_open after restart)."""
        if not self._atr.initialized or float(self._atr.value) <= 0.0:
            return False
        atr = float(self._atr.value)
        stop_dist = atr * float(self.config.atr_stop_mult)
        tp_dist = atr * float(self.config.atr_take_profit_mult)
        if side == OrderSide.BUY:
            self._stop_price = anchor - stop_dist
            self._take_profit_price = anchor + tp_dist
        else:
            self._stop_price = anchor + stop_dist
            self._take_profit_price = anchor - tp_dist
        return True

    def _restore_brackets(self, *, is_long: bool) -> None:
        entry = self._strategy_entry()
        if entry is not None:
            self._arm_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)

    def _risk_exit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._strategy_entry() is None or self._stop_price <= 0.0:
            # Missing strategy record or bracket that cannot be rebuilt: exit, never hold unprotected.
            return True
        return self._bracket_hit(high, low, is_long=is_long)

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if is_long:
            stop_hit = self._stop_price > 0.0 and low <= self._stop_price
            tp_hit = self._take_profit_price > 0.0 and high >= self._take_profit_price
            return stop_hit or tp_hit
        stop_hit = self._stop_price > 0.0 and high >= self._stop_price
        tp_hit = self._take_profit_price > 0.0 and low <= self._take_profit_price
        return stop_hit or tp_hit

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
            self._arm_brackets(side, price)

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
        self.unsubscribe_bars(self.hourly_bar_type)

    def on_reset(self) -> None:
        self._daily_fast.reset()
        self._daily_slow.reset()
        self._hourly_fast.reset()
        self._hourly_slow.reset()
        self._atr.reset()
        self._closes.clear()
        self._hourly_bullish = False
        self._hourly_bearish = False
        self._short_trade_count = 0
        self._stop_price = self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
