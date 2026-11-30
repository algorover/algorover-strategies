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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "fib-retrace-adaptive-level-bracket"


class FibRetraceAdaptiveLevelBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback: PositiveInt = 100
    fib_top_to_bottom: bool = True
    take_profit_pips: PositiveInt = 50
    stop_loss_pips: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class FibRetraceAdaptiveLevelBracket(Strategy):
    """Rolling Fibonacci retracement crossover entries with pip brackets.

    FMZ index 3443 (Adaptive-Multi-Level-Trading-Strategy-Based-on-Fibonacci-Retracement.md).
    Default top-to-bottom swing computes fib 61.8% long and 38.2% short breakthroughs;
    brackets use Pine ``mintick * 10`` pip distances from signal close (50/20 pips).
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; the
    pip bracket is then fixed from the entry signal close (average fill after a
    restart). A stop/target hit cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: FibRetraceAdaptiveLevelBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        lb = int(config.lookback)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=lb)
        self._lows: deque[float] = deque(maxlen=lb)
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if not self._has_pending():
                self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low)
        if unprotected or bracket_hit:
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return

        long_sig, short_sig, close, _, _ = signals
        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._open(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._open(OrderSide.SELL, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

    def _pip_distances(self) -> tuple[float, float]:
        pip_value = float(self.instrument.price_increment) * 10.0
        return (
            float(self.config.take_profit_pips) * pip_value,
            float(self.config.stop_loss_pips) * pip_value,
        )

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        take_profit, stop_loss = self._pip_distances()
        if long:
            self._stop_price = entry - stop_loss
            self._take_profit_price = entry + take_profit
        else:
            self._stop_price = entry + stop_loss
            self._take_profit_price = entry - take_profit

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild a missing bracket (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._stop_price > 0.0:
            return True
        average = self._average_fill()
        if average <= 0.0:
            return False
        self._set_brackets(entry=average, long=is_long)
        return self._stop_price > 0.0

    def _fib_buy_sell(self) -> tuple[float | None, float | None]:
        lb = int(self.config.lookback)
        if len(self._highs) < lb:
            return None, None
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        if self.config.fib_top_to_bottom:
            fib618 = highest - span * 0.618
            fib382 = highest - span * 0.382
        else:
            fib618 = lowest + span * 0.618
            fib382 = lowest + span * 0.382
        return fib618, fib382

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)

        buy_level, sell_level = self._fib_buy_sell()
        prev_close = self._prev_close
        long_sig = short_sig = False
        if buy_level is not None and sell_level is not None and prev_close is not None and trade:
            long_sig = prev_close <= buy_level < close
            short_sig = prev_close >= sell_level > close
        self._prev_close = close

        if not trade or buy_level is None:
            return None
        return long_sig, short_sig, close, high, low

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
