from __future__ import annotations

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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close


STRATEGY_SLUG = "prev-close-atr-trend"


class PrevCloseAtrTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    entry_atr_mult: PositiveFloat = 0.8
    exit_atr_mult: PositiveFloat = 1.7
    stop_atr_mult: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PrevCloseAtrTrend(Strategy):
    """Previous-day close plus daily ATR breakout with bracket stop and take-profit.

    FMZ index 3051 (基于前一天收盘价和ATR指标的趋势追踪策略Previous-Days-Close-with-ATR-Trend-Tracking-Strategy.md).
    Pine uses ``request.security(..., 'D', ...)`` for ATR and prior OHLC while signals run on chart
    bars. Daily series are aggregated from UTC calendar days on the signal timeframe (1h). Long when
    close>TPup and close<profitlevelup; short when close<TPdown and close>profitleveldown; bracket
    stop/limit from Pine ``strategy.exit``. Source backtest period 1h → 1-HOUR-LAST-EXTERNAL
    (catalog reused). Managed ``order_fraction`` sizing replaces fixed qty=10.

    Changelog: 2026-08-13 — levels now use the just-finalized UTC day's OHLC (yesterday) instead of
    one-day-stale ``_prev_day_*`` values when a new calendar day starts.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the source ATR
    stop latches until flat; an open position without recorded bracket levels (restart) is
    closed via the latch; reversals and post-take-profit entries open only once flat.
    """

    def __init__(self, config: PrevCloseAtrTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.01:
            raise ValueError("stop_atr_mult must be at least 0.01")
        if config.stop_atr_mult >= config.entry_atr_mult:
            raise ValueError("stop_atr_mult must be below entry_atr_mult (stop on the loss side)")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._entry_levels: tuple[OrderSide, float, float] | None = None
        self._bracket_side: OrderSide | None = None
        self.signal_bar_type = config.bar_type
        self._day_key: str | None = None
        self._day_high = 0.0
        self._day_low = 0.0
        self._day_close = 0.0
        self._daily_atr = WilderAtr(int(config.atr_length))
        self._levels: dict[str, float] | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance_day(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred entry that could not open before the next bar is stale.
        self._deferred_entry = None
        self._advance_day(bar)
        if self._risk_exit(bar):
            return
        if self._levels is None or not self._daily_atr.initialized or self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        levels = self._levels
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        long_entry = close > levels["tp_up"] and close < levels["profit_up"]
        short_entry = close < levels["tp_down"] and close > levels["profit_down"]

        if (is_long or is_short) and self._take_profit_hit(high, low, is_long=is_long):
            # Source re-enters on the same bar after the take-profit; open only once flat.
            if long_entry:
                self._entry_levels = (OrderSide.BUY, levels["sl_up"], levels["profit_up"])
                self._deferred_entry = (OrderSide.BUY, close)
            elif short_entry:
                self._entry_levels = (OrderSide.SELL, levels["sl_down"], levels["profit_down"])
                self._deferred_entry = (OrderSide.SELL, close)
            self._clear_brackets()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not is_long and long_entry:
            self._entry_levels = (OrderSide.BUY, levels["sl_up"], levels["profit_up"])
            self._reverse_to(OrderSide.BUY, close)
        elif not is_short and short_entry:
            self._entry_levels = (OrderSide.SELL, levels["sl_down"], levels["profit_down"])
            self._reverse_to(OrderSide.SELL, close)

    def _advance_day(self, bar: Bar) -> None:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        day_key = ts.strftime("%Y-%m-%d")
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        if self._day_key is None:
            self._day_key = day_key
            self._day_high = high
            self._day_low = low
            self._day_close = close
            return

        if day_key != self._day_key:
            self._finalize_day()
            self._day_key = day_key
            self._day_high = high
            self._day_low = low
            self._day_close = close
            return

        self._day_high = max(self._day_high, high)
        self._day_low = min(self._day_low, low)
        self._day_close = close

    def _finalize_day(self) -> None:
        day_close = self._day_close
        day_high = self._day_high
        day_low = self._day_low
        self._daily_atr.update(day_high, day_low, day_close)
        if self._daily_atr.initialized:
            atr = float(self._daily_atr.value)
            entr = float(self.config.entry_atr_mult)
            tp_mult = float(self.config.exit_atr_mult)
            sl_mult = float(self.config.stop_atr_mult)
            self._levels = {
                "tp_up": day_close + entr * atr,
                "tp_down": day_close - entr * atr,
                "profit_up": day_low + tp_mult * atr,
                "profit_down": day_high - tp_mult * atr,
                "sl_up": day_close + sl_mult * atr,
                "sl_down": day_close - sl_mult * atr,
            }

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return high >= self._take_profit_price
        return low <= self._take_profit_price

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source ATR stop recorded at entry; missing or foreign levels close the position."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if not positions or self._bracket_side != side or self._stop_price <= 0.0:
            # Restart or unrecorded position: the entry-day ATR level is unknown, so exit.
            return True
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._bracket_side = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the source stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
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
        levels = self._entry_levels
        if levels is not None and levels[0] == side:
            self._bracket_side, self._stop_price, self._take_profit_price = levels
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
        self._exit_pending = False
        self._deferred_entry = None
        self._entry_levels = None
        self._day_key = None
        self._daily_atr = WilderAtr(int(self.config.atr_length))
        self._levels = None
        self._clear_brackets()
