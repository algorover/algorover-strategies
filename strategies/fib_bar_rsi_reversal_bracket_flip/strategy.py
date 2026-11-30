from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


STRATEGY_SLUG = "fib-bar-rsi-reversal-bracket-flip"


class FibBarRsiReversalBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fibonacci_level: PositiveFloat = 0.618
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FibBarRsiReversalBracketFlip(Strategy):
    """Bar-scaled Fibonacci bands with RSI reversal and percent bracket exits.

    FMZ index 5805 (黄金通道反转策略Fibonacci-Retracement-Reversal-Strategy.md).
    ``highFibo = high * (1 + level)``, ``lowFibo = low * (1 - level)``; long when
    close>lowFibo and RSI<30; short when close<highFibo and RSI>70; 1% TP/SL from
    average entry refreshed each bar. Plot-only support/resistance hlines omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-21: arm percent bracket on entry bar (Pine ``strategy.exit`` same bar).

    Managed runtime contract: opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. The source
    ``stop_loss_pct`` bracket is rebuilt every bar from the actual average fill
    (``avg_px_open``), so it survives a restart; an open net position without a
    strategy position record is closed instead of held unprotected. A bracket
    hit cancels open orders and latches reduce-only closes until actually flat
    with nothing pending. An opposite signal closes reduce-only first and opens
    the new side only in ``on_position_closed`` once flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch,
    restart protection and close-then-open flip.
    """

    def __init__(self, config: FibBarRsiReversalBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, Bar] | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position and not self._exit_pending:
            exit_hit = self._bracket_hit_from_fill(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_bracket()
            self._deferred_entry = (side, close, bar)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close, bar)

    def _open(self, side: OrderSide, close: float, bar: Bar) -> None:
        self._enter(side, close)
        self._arm_bracket_from_entry(close, is_long=side == OrderSide.BUY)
        self._bracket_exit_if_hit(bar)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, bar = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, bar)

    def _bracket_hit_from_fill(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent bracket rebuilt from the actual average fill; rebuilt after a restart."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            self._take_profit_price = entry * (1.0 + tp / 100.0)
            self._vol_stop_price = entry * (1.0 - sl / 100.0)
            return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)
        self._take_profit_price = entry * (1.0 - tp / 100.0)
        self._vol_stop_price = entry * (1.0 + sl / 100.0)
        return high * 100.0 >= entry * (100.0 + sl) or low * 100.0 <= entry * (100.0 - tp)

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._rsi.update(close)

        long_sig = short_sig = False
        if trade and self._rsi.initialized:
            level = float(self.config.fibonacci_level)
            high_fibo = high * (1.0 + level)
            low_fibo = low * (1.0 - level)
            rsi_val = float(self._rsi.value)
            long_sig = close > low_fibo and rsi_val < float(self.config.rsi_oversold)
            short_sig = close < high_fibo and rsi_val > float(self.config.rsi_overbought)

        return long_sig, short_sig

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _arm_bracket_from_entry(self, entry: float, *, is_long: bool) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            self._take_profit_price = entry * (1.0 + tp)
            self._vol_stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._vol_stop_price = entry * (1.0 + sl)

    def _bracket_exit_if_hit(self, bar: Bar) -> bool:
        if self._vol_stop_price <= 0.0:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self.portfolio.is_net_long(self.config.instrument_id):
            hit = low <= self._vol_stop_price or high >= self._take_profit_price
        elif self.portfolio.is_net_short(self.config.instrument_id):
            hit = high >= self._vol_stop_price or low <= self._take_profit_price
        else:
            return False
        if hit:
            self._clear_bracket()
            self._latch_exit(True)
        return hit

    def _clear_bracket(self) -> None:
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
