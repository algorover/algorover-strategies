from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma15-cross-rr-bracket-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaSma15CrossRrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 1440
    fast_ema_length: PositiveInt = 864
    slow_ema_length: PositiveInt = 2016
    risk_reward_ratio: PositiveFloat = 4.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSma15CrossRrBracketFlip(Strategy):
    """Dual EMA crossover with SMA trend filter and 1:4 risk-reward brackets.

    FMZ index 5413 (趋势跟踪型双均线交叉策略结合SMA趋势过滤系统-Trend-Following-Dual-EMA-Crossover-Strategy-with-SMA-Trend-Filtering-System.md).
    Long on golden cross with two bullish candles and EMAs above SMA; short on
    death cross with bearish candle and EMAs below SMA; stop at bar extreme and
    target at ``4×`` risk. Source ``period: 4d`` (unsupported on Binance) →
    ``1-HOUR-LAST-EXTERNAL``; lengths rescaled ×96 (5760m/60m): SMA15→1440,
    EMA9→864, EMA21→2016. Review 2026-08-21: keep prev bar OHLC through warmup
    (was only updated on trade bars, breaking two-bullish on first live bar).

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The stop
    and target are recorded only when an entry is submitted; a bracket hit, or
    an open position without a recorded stop (e.g. after a restart), cancels
    orders and latches reduce-only closes until actually flat with no working
    orders. A flip closes reduce-only first and opens only once flat with no
    working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flips and exit latch.
    """

    def __init__(self, config: EmaSma15CrossRrBracketFlipConfig) -> None:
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
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._vol_stop = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig, close, high, low = self._advance(bar, trade=True)
        # A flip that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if (is_long or is_short) and not self._exit_pending:
            # Without a recorded stop (e.g. after a restart) the position is closed.
            if self._vol_stop <= 0.0 or self._bracket_hit(high, low, long=is_long):
                self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch()
            return

        if self._has_pending():
            return

        rr = float(self.config.risk_reward_ratio)
        if long_sig and not is_long:
            stop = low
            target = close + rr * (close - stop)
            if is_short:
                self._reverse((OrderSide.BUY, close, stop, target))
                return
            self._enter(OrderSide.BUY, close, stop, target)
        elif short_sig and not is_short:
            stop = high
            target = close - rr * (stop - close)
            if is_long:
                self._reverse((OrderSide.SELL, close, stop, target))
                return
            self._enter(OrderSide.SELL, close, stop, target)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._sma.update_raw(close)
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if (
            self._sma.initialized
            and self._fast.initialized
            and self._slow.initialized
            and self._prev_fast is not None
            and self._prev_slow is not None
            and self._prev_close is not None
            and self._prev_open is not None
        ):
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            sma = float(self._sma.value)
            two_bullish = close > open_ and self._prev_close > self._prev_open
            bearish = close < open_
            golden = crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            death = crossed_under(self._prev_fast, self._prev_slow, fast, slow)
            if trade:
                long_sig = (
                    golden
                    and close > sma
                    and two_bullish
                    and fast > sma
                    and slow > sma
                )
                short_sig = (
                    death
                    and close < sma
                    and bearish
                    and fast < sma
                    and slow < sma
                )
        if self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        self._prev_close = close
        self._prev_open = open_
        return long_sig, short_sig, close, high, low

    def _bracket_hit(self, high: float, low: float, *, long: bool) -> bool:
        if long:
            if self._vol_stop > 0.0 and low <= self._vol_stop:
                return True
            return self._take_profit_price > 0.0 and high >= self._take_profit_price
        if self._vol_stop > 0.0 and high >= self._vol_stop:
            return True
        return self._take_profit_price > 0.0 and low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._vol_stop = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, stop: float, target: float) -> bool:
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
        self._vol_stop = stop
        self._take_profit_price = target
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

    def _reverse(self, entry: tuple[OrderSide, float, float, float]) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_brackets()
        self._pending_entry = entry
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        self._enter(*pending)

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._prev_close = None
        self._prev_open = None
        self._clear_brackets()
        self._exit_pending = False
        self._pending_entry = None
