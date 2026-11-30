from __future__ import annotations

from datetime import datetime, timedelta, timezone
from enum import Enum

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-bull-bear-balance"


class CombinedSignal(Enum):
    FLAT = 0
    LONG = 1
    SHORT = -1


class CombinedSignalState:
    """Reproduce the two persistent Pine indicators and their combined signal."""

    def __init__(self, length: int, sell_level: float, buy_level: float) -> None:
        self.ema = ExponentialMovingAverage(length)
        self.sell_level = sell_level
        self.buy_level = buy_level
        self.ema_position = 0
        self.balance_position = 0
        self.previous_open: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.previous_close: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> CombinedSignal:
        self.ema.update_raw(close)
        if self.previous_close is None:
            self._store_bar(open_price, high, low, close)
            return CombinedSignal.FLAT

        if self.ema.initialized:
            highest = max(high, float(self.previous_high))
            lowest = min(low, float(self.previous_low))
            ema_value = float(self.ema.value)
            comparison_price = lowest if lowest > ema_value or highest < ema_value else highest
            if comparison_price > self.previous_close:
                self.ema_position = -1
            elif comparison_price < self.previous_close:
                self.ema_position = 1

        bull_power, bear_power = self._balance_values(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
        )
        balance = bear_power - bull_power
        if balance < self.sell_level:
            self.balance_position = -1
        elif balance >= self.buy_level:
            self.balance_position = 1

        self._store_bar(open_price, high, low, close)
        if self.ema_position == 1 and self.balance_position == 1:
            return CombinedSignal.LONG
        if self.ema_position == -1 and self.balance_position == -1:
            return CombinedSignal.SHORT
        return CombinedSignal.FLAT

    def _balance_values(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float]:
        previous_close = float(self.previous_close)
        if close < open_price:
            bull_power = (
                max(close - open_price, high - low)
                if previous_close > open_price
                else high - low
            )
            bear_power = (
                max(high - previous_close, close - low)
                if previous_close < open_price
                else max(high - open_price, close - low)
            )
        elif close > open_price:
            bull_power = (
                max(previous_close - low, high - close)
                if previous_close > open_price
                else max(open_price - low, high - close)
            )
            bear_power = high - low if previous_close > open_price else max(
                open_price - previous_close,
                high - low,
            )
        elif high - close > close - low:
            bull_power = (
                max(previous_close - open_price, high - low)
                if previous_close > open_price
                else high - low
            )
            bear_power = (
                max(high - previous_close, close - low)
                if previous_close < open_price
                else high - open_price
            )
        elif high - close < close - low:
            bull_power = (
                max(close - low, high - close)
                if close > open_price
                else open_price - low
            )
            bear_power = high - low if previous_close > open_price else max(
                open_price - close,
                high - low,
            )
        else:
            bull_power = (
                max(previous_close - open_price, high - close)
                if close > open_price
                else max(open_price - low, high - close)
                if previous_close < open_price
                else high - low
            )
            bear_power = (
                max(high - open_price, close - low)
                if previous_close > open_price
                else max(open_price - close, high - low)
                if previous_close < open_price
                else high - low
            )
        return bull_power, bear_power

    def _store_bar(self, open_price: float, high: float, low: float, close: float) -> None:
        self.previous_open = open_price
        self.previous_high = high
        self.previous_low = low
        self.previous_close = close


class DualMovingAverageBullBearBalanceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    sell_level: float = -15.0
    buy_level: float = 15.0
    reverse: bool = False
    start_day: PositiveInt = 1
    start_month: PositiveInt = 1
    start_year: PositiveInt = 2005
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 15
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualMovingAverageBullBearBalance(Strategy):
    """Trade only while the source EMA and bull-bear states agree.

    This ports FMZ strategy 438067. A disagreement produces a flat target, so
    an existing position is closed. The source has no stop-loss or take-profit.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). An opposite signal
    closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.
    """

    def __init__(self, config: DualMovingAverageBullBearBalanceConfig) -> None:
        super().__init__(config)
        if config.sell_level >= config.buy_level:
            raise ValueError("sell_level must be less than buy_level")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        try:
            start = datetime(
                int(config.start_year),
                int(config.start_month),
                int(config.start_day),
                tzinfo=timezone.utc,
            )
        except ValueError as exc:
            raise ValueError("start date is invalid") from exc
        self._start_ns = int(start.timestamp() * 1_000_000_000)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = CombinedSignalState(
            length=int(config.length),
            sell_level=float(config.sell_level),
            buy_level=float(config.buy_level),
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        if bar.ts_event <= self._start_ns:
            signal = CombinedSignal.FLAT
        if self.config.reverse:
            if signal is CombinedSignal.LONG:
                signal = CombinedSignal.SHORT
            elif signal is CombinedSignal.SHORT:
                signal = CombinedSignal.LONG
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                return
            is_long = is_short = in_position = False
        if self._has_pending_orders():
            return
        if signal is CombinedSignal.FLAT:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        side = OrderSide.BUY if signal is CombinedSignal.LONG else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_signal(self, bar: Bar) -> CombinedSignal:
        return self._signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
