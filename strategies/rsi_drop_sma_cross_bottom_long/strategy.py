from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "rsi-drop-sma-cross-bottom-long"


class RsiDropSmaCrossBottomLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_buy_max: PositiveFloat = 40.0
    rsi_drop_points: PositiveFloat = 3.0
    rsi_sell_min: PositiveFloat = 65.0
    slow_cross_fast_length: PositiveInt = 50
    slow_cross_slow_length: PositiveInt = 100
    exit_fast_length: PositiveInt = 9
    exit_slow_length: PositiveInt = 50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiDropSmaCrossBottomLong(Strategy):
    """RSI oversold drop with SMA death-cross entry; SMA golden-cross exit.

    FMZ index 4655 (捕捉底部策略Bottom-Catching-Strategy.md). Long when RSI is
    below 40, falls at least three points versus the prior bar, and SMA50
    crosses below SMA100; close when RSI exceeds 65 and SMA9 crosses above SMA50.
    Pine ``timePeriod`` backtest window filter omitted. Source ``period: 1m`` →
    ``1-MINUTE-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot and stay flat-only. The added ``stop_loss_pct`` loss exit
    (not in the source) closes reduce-only when a signal bar breaches the percentage from
    the actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; a net position without a strategy position record is
    closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: RsiDropSmaCrossBottomLongConfig) -> None:
        super().__init__(config)
        if config.slow_cross_fast_length >= config.slow_cross_slow_length:
            raise ValueError("slow_cross_fast_length must be less than slow_cross_slow_length")
        if config.exit_fast_length >= config.exit_slow_length:
            raise ValueError("exit_fast_length must be less than exit_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._entry_fast = SimpleMovingAverage(int(config.slow_cross_fast_length))
        self._entry_slow = SimpleMovingAverage(int(config.slow_cross_slow_length))
        self._exit_fast = SimpleMovingAverage(int(config.exit_fast_length))
        self._exit_slow = SimpleMovingAverage(int(config.exit_slow_length))
        self._prev_rsi: float | None = None
        self._prev_entry_fast: float | None = None
        self._prev_entry_slow: float | None = None
        self._prev_exit_fast: float | None = None
        self._prev_exit_slow: float | None = None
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
        signals = self._advance(bar, trade=False)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signals["buy"] and not in_position:
            self._enter(close)
        elif signals["sell"] and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        del trade
        close = bar.close.as_double()
        prev_rsi = self._prev_rsi
        prev_entry_fast = self._prev_entry_fast
        prev_entry_slow = self._prev_entry_slow
        prev_exit_fast = self._prev_exit_fast
        prev_exit_slow = self._prev_exit_slow
        self._rsi.update_raw(close)
        self._entry_fast.update_raw(close)
        self._entry_slow.update_raw(close)
        self._exit_fast.update_raw(close)
        self._exit_slow.update_raw(close)
        if not (
            self._rsi.initialized
            and self._entry_fast.initialized
            and self._entry_slow.initialized
            and self._exit_fast.initialized
            and self._exit_slow.initialized
            and prev_rsi is not None
            and prev_entry_fast is not None
            and prev_entry_slow is not None
            and prev_exit_fast is not None
            and prev_exit_slow is not None
        ):
            if self._rsi.initialized:
                self._prev_rsi = float(self._rsi.value) * 100.0
            if self._entry_fast.initialized and self._entry_slow.initialized:
                self._prev_entry_fast = float(self._entry_fast.value)
                self._prev_entry_slow = float(self._entry_slow.value)
            if self._exit_fast.initialized and self._exit_slow.initialized:
                self._prev_exit_fast = float(self._exit_fast.value)
                self._prev_exit_slow = float(self._exit_slow.value)
            return None
        rsi_val = float(self._rsi.value) * 100.0
        entry_fast = float(self._entry_fast.value)
        entry_slow = float(self._entry_slow.value)
        exit_fast = float(self._exit_fast.value)
        exit_slow = float(self._exit_slow.value)
        buy = (
            rsi_val < float(self.config.rsi_buy_max)
            and rsi_val < prev_rsi - float(self.config.rsi_drop_points)
            and _crossed_under(prev_entry_fast, prev_entry_slow, entry_fast, entry_slow)
        )
        sell = (
            rsi_val > float(self.config.rsi_sell_min)
            and _crossed_over(prev_exit_fast, prev_exit_slow, exit_fast, exit_slow)
        )
        self._prev_rsi = rsi_val
        self._prev_entry_fast = entry_fast
        self._prev_entry_slow = entry_slow
        self._prev_exit_fast = exit_fast
        self._prev_exit_slow = exit_slow
        return {"buy": buy, "sell": sell}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_rsi = None
        self._prev_entry_fast = self._prev_entry_slow = None
        self._prev_exit_fast = self._prev_exit_slow = None
        self._exit_pending = False
