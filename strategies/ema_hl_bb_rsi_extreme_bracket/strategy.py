from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-hl-bb-rsi-extreme-bracket"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _BollingerBands:
    def __init__(self, length: int, std_dev: float) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._std_dev = std_dev
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.upper = self.lower = None
            return
        basis = sum(self._values) / len(self._values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._values) / len(self._values))
        offset = self._std_dev * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None


class EmaHlBbRsiExtremeBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 3
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ema_length: PositiveInt = 200
    stop_loss_ticks: PositiveInt = 50
    take_profit_ticks: PositiveInt = 100
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaHlBbRsiExtremeBracket(Strategy):
    """EMA-of-extremes trend filter with BB/RSI breakout entries and bar brackets.

    FMZ index 3336 — Bollinger-Bands-and-RSI-Trend-Following-Strategy.md. Short when
    ``low < ema(low,200)``, ``RSI < 30``, and ``low < lower BB``; long when
    ``high > ema(high,200)``, ``RSI > 70``, and ``high > upper BB``. Brackets anchor
    to the signal bar high/low using ``50`` / ``100`` instrument ticks (Pine
    ``syminfo.mintick*5*10`` / ``syminfo.mintick*10*10``, 2:1 reward-to-risk).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: replaced mistaken ``0.5%``/``1.0%`` bracket defaults with
    tick offsets; opposite entry now flips like Pine ``strategy.entry``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite entry closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. Brackets are fixed when the entry is submitted and checked on
    completed bars before any signal; when none is recorded (for example after a restart)
    they are rebuilt with the same tick distances from the actual average entry price. A
    stop hit cancels open orders and latches reduce-only closing until flat with nothing
    pending; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket rebuild from the actual fill and exit latch.
    """

    def __init__(self, config: EmaHlBbRsiExtremeBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._bb = _BollingerBands(int(config.bb_length), float(config.bb_mult))
        self._ema_high: float | None = None
        self._ema_low: float | None = None
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._take_profit_hit(high, low, is_long=is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            self._clear_brackets()
            return
        if signals is None or self._has_pending():
            return

        if is_long and signals["short_entry"]:
            self._flip(OrderSide.SELL, close, high, low)
        elif is_short and signals["long_entry"]:
            self._flip(OrderSide.BUY, close, high, low)
        elif not is_long and not is_short:
            if signals["long_entry"]:
                self._enter(OrderSide.BUY, close, high, low, is_long=True)
            elif signals["short_entry"]:
                self._enter(OrderSide.SELL, close, high, low, is_long=False)

    def _flip(self, side: OrderSide, close: float, high: float, low: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, close, high, low)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_brackets()

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, close, high, low, is_long=side == OrderSide.BUY)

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
        self._clear_brackets()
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
        if self._sl_price <= 0.0:
            # No recorded bracket (e.g. after a restart): rebuild from the actual fill.
            self._rebuild_brackets(entry, is_long=is_long)
        if is_long:
            return low <= self._sl_price
        return high >= self._sl_price

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._tp_price <= 0.0:
            return False
        return high >= self._tp_price if is_long else low <= self._tp_price

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._bb.update(close)
        self._ema_high = ema_next(self._ema_high, high, int(self.config.ema_length))
        self._ema_low = ema_next(self._ema_low, low, int(self.config.ema_length))
        if (
            not self._rsi.initialized
            or not self._bb.initialized
            or self._ema_high is None
            or self._ema_low is None
        ):
            return None
        assert self._bb.upper is not None and self._bb.lower is not None
        rsi_pct = float(self._rsi.value) * 100.0
        long_entry = (
            high > self._ema_high
            and rsi_pct > float(self.config.rsi_overbought)
            and high > self._bb.upper
        )
        short_entry = (
            low < self._ema_low
            and rsi_pct < float(self.config.rsi_oversold)
            and low < self._bb.lower
        )
        if not trade:
            return None
        return {"long_entry": long_entry, "short_entry": short_entry}

    def _tick_size(self) -> float:
        assert self.instrument is not None
        return float(self.instrument.price_increment)

    def _set_brackets(self, *, high: float, low: float, is_long: bool) -> None:
        tick = self._tick_size()
        sl = float(self.config.stop_loss_ticks) * tick
        tp = float(self.config.take_profit_ticks) * tick
        if is_long:
            self._sl_price = low - sl
            self._tp_price = high + tp
        else:
            self._sl_price = high + sl
            self._tp_price = low - tp

    def _rebuild_brackets(self, entry: float, *, is_long: bool) -> None:
        self._set_brackets(high=entry, low=entry, is_long=is_long)

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(
        self,
        side: OrderSide,
        close: float,
        high: float,
        low: float,
        *,
        is_long: bool,
    ) -> None:
        quantity = self._qty(close)
        if quantity is None:
            return
        self._set_brackets(high=high, low=low, is_long=is_long)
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
        self._rsi.reset()
        self._bb = _BollingerBands(int(self.config.bb_length), float(self.config.bb_mult))
        self._ema_high = None
        self._ema_low = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
