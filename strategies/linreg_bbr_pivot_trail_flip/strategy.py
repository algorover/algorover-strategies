from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "linreg-bbr-pivot-trail-flip"


def _linreg(values: list[float], length: int) -> float:
    xs = list(range(length))
    ys = values[-length:]
    x_mean = sum(xs) / length
    y_mean = sum(ys) / length
    numerator = sum((xs[index] - x_mean) * (ys[index] - y_mean) for index in range(length))
    denominator = sum((xs[index] - x_mean) ** 2 for index in range(length))
    if denominator == 0.0:
        return ys[-1]
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1)


class LinregBbrPivotTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    linreg_length: PositiveInt = 40
    bb_mult: PositiveFloat = 2.0
    overbought: float = 1.0
    oversold: float = 0.0
    stop_loss_pct: PositiveFloat = 0.12
    trail_activation_pct: PositiveFloat = 0.083
    trail_offset_pct: PositiveFloat = 0.017
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class LinregBbrPivotTrailFlip(Strategy):
    """Linreg BB percent-b pivot changes with trailing stop exits.

    FMZ index 5237 (Adaptive-Bollinger-Trend-Tracking-Strategy.md). Uses linreg
    middle band and stdev envelope; ``bbr`` pivot markers update on oversold/overbought
    crosses and any level change triggers long/short entries. Pine ``strategy.exit``
    point stops (70/50/10) converted to entry-price percents. Decorative linreg+ATR
    plots omitted. Source ``period: 1h`` maps to ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite pivot signal closes the
    open position reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders. The source
    stop/trailing exit is checked on every completed bar (also during indicator
    warmup); it cancels open orders and latches reduce-only closing until flat with
    nothing pending, with no entry on that path. After a restart the stop and trail
    anchor are rebuilt from the actual average entry price; a net position without a
    strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop rebuild from avg_px_open after restart and exit latch.
    """

    def __init__(self, config: LinregBbrPivotTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.linreg_length)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._highs: deque[float] = deque(maxlen=length + 2)
        self._lows: deque[float] = deque(maxlen=length + 2)
        self._prev_bbr: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._pintaverde = 0.0
        self._pintarojo = 0.0
        self._prev_pintaverde = 0.0
        self._prev_pintarojo = 0.0
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._extreme_price = 0.0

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

        prev_pintaverde = self._prev_pintaverde
        prev_pintarojo = self._prev_pintarojo
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._trail_exit(is_long=is_long, high=high, low=low)
        if self._exit_pending or exit_hit:
            self._reset_trade()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        buy_signal = state["pintaverde"] != prev_pintaverde
        sell_signal = state["pintarojo"] != prev_pintarojo

        if self._has_pending():
            return

        if buy_signal:
            if not is_long:
                self._open_or_defer(OrderSide.BUY, close, high, low, reverse=is_short)
        elif sell_signal:
            if not is_short:
                self._open_or_defer(OrderSide.SELL, close, high, low, reverse=is_long)

    def _open_or_defer(
        self, side: OrderSide, price: float, high: float, low: float, *, reverse: bool,
    ) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._reset_trade()
            self._deferred_entry = (side, price, high, low)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price, high, low)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, high, low = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, high, low)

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

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.linreg_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)
        basis = _linreg(window, length)
        sample = window[-length:]
        stdev = sqrt(sum((value - sum(sample) / length) ** 2 for value in sample) / length)
        dev = float(self.config.bb_mult) * stdev
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        bands = self._bands()
        if bands is None or self._prev_bbr is None or self._prev_high is None or self._prev_low is None:
            if bands is not None:
                _, upper, lower = bands
                span = upper - lower
                bbr = (close - lower) / span if span else 0.5
                self._prev_bbr = bbr
                self._prev_high = high
                self._prev_low = low
                self._prev_pintaverde = self._pintaverde
                self._prev_pintarojo = self._pintarojo
            return None

        _, upper, lower = bands
        span = upper - lower
        bbr = (close - lower) / span if span else 0.5
        prev_bbr = self._prev_bbr

        if prev_bbr < float(self.config.oversold) and bbr > float(self.config.oversold):
            self._pintaverde = self._prev_low
        if prev_bbr > float(self.config.overbought) and bbr < float(self.config.overbought):
            self._pintarojo = self._prev_high

        self._prev_pintaverde = self._pintaverde
        self._prev_pintarojo = self._pintarojo
        self._prev_bbr = bbr
        self._prev_high = high
        self._prev_low = low
        if not trade:
            return None
        return {"pintaverde": self._pintaverde, "pintarojo": self._pintarojo}

    def _open(self, side: OrderSide, price: float, high: float, low: float) -> None:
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
        self._entry_price = price
        sl = float(self.config.stop_loss_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = price * (1.0 - sl)
            self._extreme_price = high
        else:
            self._stop_price = price * (1.0 + sl)
            self._extreme_price = low
        self._trail_active = False

    def _trail_exit(self, *, is_long: bool, high: float, low: float) -> bool:
        """Return True when the stop/trail (or a missing position record) requires an exit."""
        entry = self._entry_price
        if entry <= 0.0:
            # Restart: rebuild the stop and trail anchor from the actual average entry.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0:
                return True
            self._entry_price = entry
            self._extreme_price = entry
            self._trail_active = False
            sl0 = float(self.config.stop_loss_pct) / 100.0
            self._stop_price = entry * (1.0 - sl0) if is_long else entry * (1.0 + sl0)

        activation = float(self.config.trail_activation_pct) / 100.0
        offset = float(self.config.trail_offset_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0

        if is_long:
            self._extreme_price = max(self._extreme_price, high)
            if not self._trail_active and high >= entry * (1.0 + activation):
                self._trail_active = True
            if self._trail_active:
                self._stop_price = max(self._stop_price, self._extreme_price * (1.0 - offset))
            else:
                self._stop_price = entry * (1.0 - sl)
            if low <= self._stop_price:
                return True
        else:
            self._extreme_price = min(self._extreme_price, low)
            if not self._trail_active and low <= entry * (1.0 - activation):
                self._trail_active = True
            if self._trail_active:
                self._stop_price = min(self._stop_price, self._extreme_price * (1.0 + offset))
            else:
                self._stop_price = entry * (1.0 + sl)
            if high >= self._stop_price:
                return True
        return False

    def _reset_trade(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trail_active = False
        self._extreme_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._prev_bbr = None
        self._prev_high = None
        self._prev_low = None
        self._pintaverde = 0.0
        self._pintarojo = 0.0
        self._prev_pintaverde = 0.0
        self._prev_pintarojo = 0.0
        self._reset_trade()
        self._exit_pending = False
        self._deferred_entry = None
