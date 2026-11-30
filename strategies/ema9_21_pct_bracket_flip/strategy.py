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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema9-21-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class Ema921PctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class Ema921PctBracketFlip(Strategy):
    """EMA(9)/EMA(21) cross flip with entry percent brackets.

    FMZ index 3906 (Multi-Indicator-Crossover-Trend-Following-Strategy-with-Fibonacci-Retracement-and-Stop-Loss-Take-Profit-Optimization-System.md).
    Pine entries are EMA cross only; Fibonacci levels and trend labels are display-only.
    Brackets at 2% stop / 4% take-profit from entry close. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; the
    brackets are then fixed from the entry signal close. A stop/limit hit cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: Ema921PctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(close, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (is_long and self._bracket_hit(long=True, high=high, low=low)) or (
            is_short and self._bracket_hit(long=False, high=high, low=low)
        )
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, is_long)

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._reverse(side, price)
        else:
            self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(entry=price, long=side == OrderSide.BUY)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_slow is not None:
                long_sig = _crossed_over(prev_fast, prev_slow, fast_val, slow_val)
                short_sig = _crossed_under(prev_fast, prev_slow, fast_val, slow_val)
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return long_sig, short_sig

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild a missing bracket (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._stop_price > 0.0:
            return True
        average = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if average <= 0.0:
            return False
        self._set_brackets(entry=average, long=is_long)
        return True

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        take_frac = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = entry * (1.0 - stop_frac)
            self._take_profit_price = entry * (1.0 + take_frac)
        else:
            self._stop_price = entry * (1.0 + stop_frac)
            self._take_profit_price = entry * (1.0 - take_frac)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    # ------------------------------------------------------------ order state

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
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
