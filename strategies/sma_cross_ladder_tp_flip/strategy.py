from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-ladder-tp-flip"


class SmaCrossLadderTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 42
    slow_sma_length: PositiveInt = 84
    stop_loss_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    take_profit_1_pct: PositiveFloat = 1.0
    take_profit_2_pct: PositiveFloat = 2.0
    take_profit_3_pct: PositiveFloat = 3.0
    take_profit_4_pct: PositiveFloat = 4.0
    take_profit_1_qty_pct: PositiveFloat = 25.0
    take_profit_2_qty_pct: PositiveFloat = 25.0
    take_profit_3_qty_pct: PositiveFloat = 25.0
    take_profit_4_qty_pct: PositiveFloat = 25.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


def _tp_pcts(config: SmaCrossLadderTpFlipConfig) -> tuple[float, float, float, float]:
    return (
        float(config.take_profit_1_pct),
        float(config.take_profit_2_pct),
        float(config.take_profit_3_pct),
        float(config.take_profit_4_pct),
    )


def _tp_qty_pcts(config: SmaCrossLadderTpFlipConfig) -> tuple[float, float, float, float]:
    return (
        float(config.take_profit_1_qty_pct),
        float(config.take_profit_2_qty_pct),
        float(config.take_profit_3_qty_pct),
        float(config.take_profit_4_qty_pct),
    )


class SmaCrossLadderTpFlip(Strategy):
    """SMA crossover flip with four partial percent take-profits.

    FMZ index 3742 (Multiple-Percentage-Profit-Exits-Strategy.md). Pine SMA
    14/28 crossover entries with four ``strategy.exit`` legs at 1/2/3/4% profit
    (25% qty each) and shared 2% stop. Source ``period: 3h`` unsupported on
    Binance → ``1-HOUR-LAST-EXTERNAL``; SMA lengths rescaled 14→42 and 28→84
    (180m/60m ratio).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The four take-profit legs are scalar parameters (``take_profit_1..4_pct`` and
    ``take_profit_1..4_qty_pct``) in place of the fixed four-value lists; partial exits
    remain reduce-only market orders. ``stop_loss_pct`` is the loss exit measured from the
    actual average fill (``avg_px_open``) on completed bars: a breach cancels open orders
    and closes reduce-only through a persistent latch until flat with nothing pending; a
    position without a strategy record is closed the same way. After a restart the ladder
    restarts from the remaining position size. A flip closes first and opens the new side
    only after ``on_position_closed`` proves the account flat.
    """

    def __init__(self, config: SmaCrossLadderTpFlipConfig) -> None:
        super().__init__(config)
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if abs(sum(_tp_qty_pcts(config)) - 100.0) > 1e-9:
            raise ValueError("take_profit_1..4_qty_pct must sum to 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._prev_close: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._take_profit_stage = 0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_exit:
            self._reset_position_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        if is_long or is_short:
            self._manage_take_profits(is_long=is_long, high=high, low=low)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        if long_sig and not is_long:
            if is_short:
                self._reset_position_state()
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            if is_long:
                self._reset_position_state()
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _rounded_distance(self, entry: float, percent: float) -> float:
        assert self.instrument is not None
        tick = self.instrument.price_increment.as_double()
        ticks = round(percent / 100.0 * entry / tick)
        return ticks * tick

    def _manage_take_profits(self, *, is_long: bool, high: float, low: float) -> None:
        entry = self._fill_price()
        if entry is None:
            return
        if self._entry_quantity <= 0.0:
            # Restart: the original entry size is unknown; ladder the remaining position.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            self._entry_quantity = float(positions[0].quantity) if positions else 0.0
            self._exited_quantity = 0.0
            self._take_profit_stage = 0
        reached_stage = self._take_profit_stage
        for index, target_pct in enumerate(_tp_pcts(self.config), start=1):
            distance = self._rounded_distance(entry, target_pct)
            reached = high >= entry + distance if is_long else low <= entry - distance
            if reached:
                reached_stage = index
        if reached_stage > self._take_profit_stage:
            self._submit_partial_exit(is_long, reached_stage)

    def _submit_partial_exit(self, is_long: bool, reached_stage: int) -> None:
        assert self.instrument is not None
        percentages = _tp_qty_pcts(self.config)
        cumulative = sum(percentages[:reached_stage]) / 100.0
        desired_exited = self._entry_quantity * cumulative
        raw_quantity = max(0.0, desired_exited - self._exited_quantity)
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )
        self._exited_quantity += quantity.as_double()
        self._take_profit_stage = reached_stage

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if trade and self._fast.initialized and self._slow.initialized:
            if prev_fast is not None and prev_slow is not None:
                fast_val = float(self._fast.value)
                slow_val = float(self._slow.value)
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
        if self._slow.initialized:
            self._prev_slow = float(self._slow.value)
        self._prev_close = close
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the open side first; the new side is sized only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._entry_quantity = quantity.as_double()
        self._exited_quantity = 0.0
        self._take_profit_stage = 0
        return True

    def _reset_position_state(self) -> None:
        self._entry_quantity = 0.0
        self._exited_quantity = 0.0
        self._take_profit_stage = 0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
