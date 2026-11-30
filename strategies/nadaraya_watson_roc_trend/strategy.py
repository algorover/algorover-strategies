from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Sequence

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


STRATEGY_SLUG = "nadaraya-watson-roc-trend"


def calculate_entry_signals(
    closes: Sequence[float],
    *,
    roc_window_size: int,
    nw_multiplier: float,
) -> tuple[bool, bool]:
    """Return the literal long and short conditions from the Pine source.

    The source labels the expression as a Nadaraya-Watson envelope, but its
    entry condition uses only the current source value and multiplier squared.
    Its window size and bandwidth inputs do not participate in the calculation.
    """
    if roc_window_size < 1 or len(closes) <= roc_window_size:
        return False, False
    current = float(closes[-1])
    previous = float(closes[-2])
    base = float(closes[-roc_window_size - 1])
    if base == 0.0:
        return False, False
    roc = 100.0 * (current - base) / base
    envelope_offset = nw_multiplier * nw_multiplier
    long_signal = current + envelope_offset > 0.0 and roc > 0.0 and current > previous
    short_signal = current - envelope_offset < 0.0 and roc < 0.0 and current < previous
    return long_signal, short_signal


def calculate_exit_prices(
    *,
    entry_price: float,
    close: float,
    tick_size: float,
    pip_multiplier: float,
    stop_loss_pips: float,
    take_profit_multiplier: float,
    is_long: bool,
) -> tuple[float, float]:
    """Translate Pine's price-like ``loss`` and ``profit`` values as ticks."""
    pip_value = stop_loss_pips * pip_multiplier
    loss_distance = (close - pip_value) * tick_size
    profit_distance = (close + pip_value * take_profit_multiplier) * tick_size
    if is_long:
        return entry_price - loss_distance, entry_price + profit_distance
    return entry_price + loss_distance, entry_price - profit_distance


class NadarayaWatsonRocTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    nw_window_size: float = 500.0
    nw_bandwidth: float = 8.0
    nw_multiplier: float = 3.0
    roc_window_size: PositiveInt = 9
    pip_multiplier: PositiveFloat = 0.0001
    stop_loss_pips: PositiveFloat = 4.0
    take_profit_multiplier: PositiveFloat = 2.1
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class NadarayaWatsonRocTrend(Strategy):
    """Literal bar-based migration of FMZ strategy 439361.

    Market entries retain Pine's default one-unit size and reverse when the
    opposite condition appears. Pine ``strategy.exit`` interprets ``loss`` and
    ``profit`` as tick distances, even though the source supplies price-like
    values. This implementation deliberately preserves that behavior. Exit
    levels calculated at one bar close become eligible on the following bar.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    fixed ``trade_size``). The source one-unit order is mapped to ``order_fraction`` at the
    median ETHUSDT daily close. An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source tick-distance
    stop/target stays anchored to the actual average entry and is rebuilt from it after a
    restart; a net position without a strategy position record is closed. Bracket exits
    latch until flat with nothing pending.
    """

    def __init__(self, config: NadarayaWatsonRocTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_pips < 0.0001:
            raise ValueError("stop_loss_pips must be at least 0.0001")
        if config.nw_window_size < 0.0:
            raise ValueError("nw_window_size must be non-negative")
        if config.warmup_days < int(config.roc_window_size) + 1:
            raise ValueError("warmup_days must cover the ROC lookback")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.roc_window_size) + 1)
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        high = bar.high.as_double()
        low = bar.low.as_double()
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if is_long or is_short:
            self._refresh_brackets(close, is_long=is_long)

        long_signal, short_signal = signals
        if long_signal and not is_long:
            self._clear_brackets()
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            self._clear_brackets()
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        self._closes.append(bar.close.as_double())
        if not trade or len(self._closes) <= int(self.config.roc_window_size):
            return None
        return calculate_entry_signals(
            self._closes,
            roc_window_size=int(self.config.roc_window_size),
            nw_multiplier=float(self.config.nw_multiplier),
        )

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_brackets(self, close: float, *, is_long: bool) -> None:
        avg_entry = self._avg_entry()
        if avg_entry is None or avg_entry <= 0.0 or self.instrument is None:
            return
        tick_size = self.instrument.price_increment.as_double()
        pip_value = float(self.config.stop_loss_pips) * float(self.config.pip_multiplier)
        loss_ticks = close - pip_value
        profit_ticks = close + pip_value * float(self.config.take_profit_multiplier)
        if loss_ticks <= 0.0 or profit_ticks <= 0.0:
            self._clear_brackets()
            return
        self._stop_price, self._take_profit_price = calculate_exit_prices(
            entry_price=avg_entry,
            close=close,
            tick_size=tick_size,
            pip_multiplier=float(self.config.pip_multiplier),
            stop_loss_pips=float(self.config.stop_loss_pips),
            take_profit_multiplier=float(self.config.take_profit_multiplier),
            is_long=is_long,
        )

    def _bracket_hit(self, *, low: float, high: float, is_long: bool) -> bool:
        if is_long:
            return (self._stop_price > 0.0 and low <= self._stop_price) or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return (self._stop_price > 0.0 and high >= self._stop_price) or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source bracket from the actual average entry; no position record means exit."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or float(positions[0].avg_px_open) <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        return self._bracket_hit(low=low, high=high, is_long=is_long)

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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
        self._closes.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
