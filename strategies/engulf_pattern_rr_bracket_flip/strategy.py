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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "engulf-pattern-rr-bracket-flip"


class EngulfPatternRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    risk_reward: PositiveFloat = 1.5
    only_long: bool = False
    only_short: bool = False
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EngulfPatternRrBracketFlip(Strategy):
    """Two-bar engulfing-style patterns with prior-bar stop and RR take profit.

    FMZ index 4887 (漢越-基於多EMAATR和RSI的趨勢順勢交易策略-Han-Yue-Trend-Following-Trading-Strategy-Based-on-Multiple-EMAs-ATR-and-RSI.md).
  Executable Pine uses ``mua``/``ban`` candle filters (not the commented EMA/ATR legs).
    Long when prior bearish body with lower wick dominance and current close above prior high;
    short symmetric. Stop at prior bar low/high; TP at RR multiple of risk distance.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Managed capital-fraction
    sizing replaces Pine percent-risk qty. As ported, the structural stop is the
    signal bar's own low/high (the bar buffer already holds the signal bar).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The
    structural stop fixed at entry is the loss exit; an open position without
    recorded brackets (e.g. after restart) cannot rebuild the bar-derived stop
    and is closed through the exit latch. A bracket hit cancels orders and
    latches reduce-only closes until actually flat with no working orders (no
    entry on that bar). A reversal closes reduce-only first and opens only once
    flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch,
    restart protection and close-then-open reversals.
    """

    def __init__(self, config: EngulfPatternRrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=3)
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
            self._store_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        high = bar.high.as_double()
        low = bar.low.as_double()

        if (is_long or is_short) and not self._exit_pending:
            # No recorded structural stop (e.g. after restart): exit, never hold blind.
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0 or self._bracket_hit(
                is_long=is_long, is_short=is_short, high=high, low=low,
            ):
                self._exit_pending = True
                self._clear_brackets()

        long_sig, short_sig = self._signals(bar)
        self._store_bar(bar)

        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        rr = float(self.config.risk_reward)

        if long_sig and not self.config.only_short and not is_long:
            stop = self._bars[-1][2]
            risk = close - stop
            entry = (OrderSide.BUY, close, stop, close + risk * rr) if risk > 0.0 else None
            if is_short:
                self._reverse(entry)
            elif entry is not None:
                self._open(*entry)
        elif short_sig and not self.config.only_long and not is_short:
            stop = self._bars[-1][1]
            risk = stop - close
            entry = (OrderSide.SELL, close, stop, close - risk * rr) if risk > 0.0 else None
            if is_long:
                self._reverse(entry)
            elif entry is not None:
                self._open(*entry)

    def _open(self, side: OrderSide, price: float, stop: float, take_profit: float) -> None:
        if self._enter(side, price):
            self._stop_price = stop
            self._take_profit_price = take_profit

    def _signals(self, bar: Bar) -> tuple[bool, bool]:
        if len(self._bars) < 1:
            return False, False
        prev_open, prev_high, prev_low, prev_close = self._bars[-1]
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        mua = (
            prev_open > prev_close
            and (prev_close - prev_low) > (prev_high - prev_close)
            and close > open_price
            and close > prev_high
        )
        ban = (
            prev_close > prev_open
            and (prev_high - prev_close) > (prev_close - prev_low)
            and open_price > close
            and close < prev_low
        )
        return mua, ban

    def _store_bar(self, bar: Bar) -> None:
        self._bars.append(
            (
                bar.open.as_double(),
                bar.high.as_double(),
                bar.low.as_double(),
                bar.close.as_double(),
            ),
        )

    def _bracket_hit(self, *, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        if is_short:
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        self._open(*pending)

    def _reverse(self, entry: tuple[OrderSide, float, float, float] | None) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_brackets()
        self._pending_entry = entry
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._pending_entry = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        """Numeric smoke path for unittest."""
        signals = self._signals(bar)
        if trade:
            self._store_bar(bar)
        return signals
