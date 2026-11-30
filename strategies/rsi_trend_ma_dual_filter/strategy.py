from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _source_signal(
    *,
    previous_rsi: float,
    rsi: float,
    close: float,
    trend_ma: float,
    oversold: float,
    overbought: float,
    use_trend_filter: bool,
) -> int:
    """Return the Pine entry direction for one completed bar."""
    crossed_above_oversold = rsi > oversold and previous_rsi <= oversold
    crossed_below_overbought = rsi < overbought and previous_rsi >= overbought
    if crossed_above_oversold and (not use_trend_filter or close > trend_ma):
        return 1
    if crossed_below_overbought and (not use_trend_filter or close < trend_ma):
        return -1
    return 0


class _WilderRsi:
    """Calculate TradingView-style RSI from closing prices."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.previous_close: float | None = None
        self.gains: deque[float] = deque(maxlen=period)
        self.losses: deque[float] = deque(maxlen=period)
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> None:
        if self.previous_close is None:
            self.previous_close = close
            return
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.period:
                return
            self.average_gain = sum(self.gains) / self.period
            self.average_loss = sum(self.losses) / self.period
        else:
            self.average_gain = (
                self.average_gain * (self.period - 1) + gain
            ) / self.period
            self.average_loss = (
                self.average_loss * (self.period - 1) + loss
            ) / self.period
        if self.average_loss == 0.0:
            self.value = 100.0
        else:
            strength = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + strength)


STRATEGY_SLUG = "rsi-trend-ma-dual-filter"


class RsiTrendMaDualFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 70.0
    ma_length: PositiveInt = 200
    use_trend_filter: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiTrendMaDualFilter(Strategy):
    """Reverse between long and short on trend-filtered RSI threshold crosses.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open side reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: RsiTrendMaDualFilterConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.oversold > 50.0:
            raise ValueError("oversold must be <= 50")
        if config.overbought > 100.0:
            raise ValueError("overbought must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._previous_rsi: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending:
            entry = self._avg_entry()
            if entry is None or self._loss_exit_hit(
                entry, bar.high.as_double(), bar.low.as_double(), is_long=is_long,
            ):
                self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal == 0 or self._has_pending():
            return

        side = None
        if signal > 0 and not is_long:
            side = OrderSide.BUY
        elif signal < 0 and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, bar.close.as_double())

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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_exit_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> int:
        close = bar.close.as_double()
        self._closes.append(close)
        self._rsi.update(close)
        if self._rsi.value is None:
            return 0

        current_rsi = self._rsi.value
        previous_rsi = self._previous_rsi
        self._previous_rsi = current_rsi
        if len(self._closes) < int(self.config.ma_length) or previous_rsi is None:
            return 0
        trend_ma = sum(self._closes) / len(self._closes)
        return _source_signal(
            previous_rsi=previous_rsi,
            rsi=current_rsi,
            close=close,
            trend_ma=trend_ma,
            oversold=float(self.config.oversold),
            overbought=float(self.config.overbought),
            use_trend_filter=self.config.use_trend_filter,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        assert self.instrument is not None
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
        self._exit_pending = False
        self._deferred_entry = None
