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


STRATEGY_SLUG = "rsi-trend-trailing-stop"


class RsiTrendTrailingStopConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    overbought_threshold: PositiveFloat = 90.0
    oversold_threshold: PositiveFloat = 10.0
    slow_ma_length: PositiveInt = 200
    fast_ma_length: PositiveInt = 50
    ma_type: str = "EMA"
    tick_size: PositiveFloat = 0.5
    trend_filter: bool = True
    trailing_stop_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class _MovingAverage:
    """Small deterministic SMA/EMA implementation with Pine-compatible updates."""

    def __init__(self, length: int, ma_type: str) -> None:
        self.length = length
        self.ma_type = ma_type
        self.values: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self.count = 0

    @property
    def initialized(self) -> bool:
        return self.count >= self.length

    def update(self, value: float) -> None:
        self.count += 1
        if self.ma_type == "EMA":
            alpha = 2.0 / (self.length + 1.0)
            self.value = value if self.value is None else alpha * value + (1.0 - alpha) * self.value
            return
        self.values.append(value)
        self.value = sum(self.values) / len(self.values)

    def reset(self) -> None:
        self.values.clear()
        self.value = None
        self.count = 0


class _WilderRsi:
    """Wilder RSI matching Pine's RMA-based formula after its seed window."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.previous is None:
            self.previous = value
            return
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.length:
                return
            self.average_gain = sum(self.gains) / self.length
            self.average_loss = sum(self.losses) / self.length
        else:
            self.average_gain = (
                self.average_gain * (self.length - 1) + gain
            ) / self.length
            self.average_loss = (
                self.average_loss * (self.length - 1) + loss
            ) / self.length
        if self.average_loss == 0.0:
            self.value = 100.0
        elif self.average_gain == 0.0:
            self.value = 0.0
        else:
            ratio = self.average_gain / self.average_loss
            self.value = 100.0 - 100.0 / (1.0 + ratio)

    def reset(self) -> None:
        self.previous = None
        self.gains.clear()
        self.losses.clear()
        self.average_gain = None
        self.average_loss = None
        self.value = None


class RsiTrendTrailingStop(Strategy):
    """RSI(2) pullback entries in the prevailing fast/slow MA trend.

    The FMZ source evaluates conditions on hourly close bars and allows one net
    position. A one-percent trailing stop is represented with each bar's high
    and low while retaining a ratcheting stop level. The source's tick-size
    conversion cancels algebraically, leaving the same percentage price gap.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 1.0 HYPE ``order_quantity`` maps to
    ``order_fraction``). An opposite signal closes the open side reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders (the source reversed with one double-quantity order). The trailing
    stop's first anchor is never looser than the actual average entry price, so a
    restart rebuilds protection from ``avg_px_open``; a net position without a strategy
    position record is closed through a persistent exit latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open trail anchor and exit latch.
    """

    def __init__(self, config: RsiTrendTrailingStopConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.trailing_stop_pct < 100:
            raise ValueError("trailing_stop_pct must be at least 0.01 and below 100")
        ma_type = config.ma_type.upper()
        if ma_type not in {"EMA", "SMA"}:
            raise ValueError("ma_type must be EMA or SMA")
        if config.fast_ma_length >= config.slow_ma_length:
            raise ValueError("fast_ma_length must be less than slow_ma_length")
        if config.oversold_threshold >= config.overbought_threshold:
            raise ValueError("oversold_threshold must be less than overbought_threshold")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ma = _MovingAverage(int(config.fast_ma_length), ma_type)
        self._slow_ma = _MovingAverage(int(config.slow_ma_length), ma_type)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._trail_side: OrderSide | None = None
        self._trail_extreme: float | None = None
        self._trail_stop: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._avg_entry() is None:
            # Net position without a strategy position record: exit rather than hold.
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                self._reset_trail()
                self._advance(bar)
                return
            is_long = is_short = in_position = False
        if self._trailing_stop_hit(bar, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._reset_trail()
            self._advance(bar)
            return

        long_signal, short_signal = self._advance(bar)
        if self._has_pending():
            return
        side = None
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        self._reset_trail()
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, bar.close.as_double())
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._fast_ma.update(close)
        self._slow_ma.update(close)
        self._rsi.update(close)
        if not (self._fast_ma.initialized and self._slow_ma.initialized and self._rsi.initialized):
            return False, False
        assert self._fast_ma.value is not None
        assert self._slow_ma.value is not None
        assert self._rsi.value is not None
        return self.entry_signals(
            close=close,
            fast_ma=self._fast_ma.value,
            slow_ma=self._slow_ma.value,
            rsi=self._rsi.value,
            oversold_threshold=float(self.config.oversold_threshold),
            overbought_threshold=float(self.config.overbought_threshold),
            trend_filter=self.config.trend_filter,
        )

    @staticmethod
    def entry_signals(
        *,
        close: float,
        fast_ma: float,
        slow_ma: float,
        rsi: float,
        oversold_threshold: float,
        overbought_threshold: float,
        trend_filter: bool,
    ) -> tuple[bool, bool]:
        """Return continuous long and short conditions from the FMZ source."""
        long_signal = fast_ma > slow_ma and rsi < oversold_threshold
        short_signal = fast_ma < slow_ma and rsi > overbought_threshold
        if trend_filter:
            long_signal = long_signal and close > slow_ma
            short_signal = short_signal and close < slow_ma
        return long_signal, short_signal

    def _trailing_stop_hit(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        if not is_long and not is_short:
            self._reset_trail()
            return False
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        offset = close * float(self.config.trailing_stop_pct) / 100.0
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if side != self._trail_side:
            self._trail_side = side
            self._trail_extreme = high if is_long else low
            entry = self._avg_entry()
            if entry is not None:
                # First anchor never looser than the actual fill (also after a restart).
                self._trail_extreme = max(high, entry) if is_long else min(low, entry)
            self._trail_stop = self._trail_extreme - offset if is_long else self._trail_extreme + offset
        elif is_long:
            self._trail_extreme = max(float(self._trail_extreme), high)
            self._trail_stop = max(float(self._trail_stop), self._trail_extreme - offset)
        else:
            self._trail_extreme = min(float(self._trail_extreme), low)
            self._trail_stop = min(float(self._trail_stop), self._trail_extreme + offset)
        return low <= float(self._trail_stop) if is_long else high >= float(self._trail_stop)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _reset_trail(self) -> None:
        self._trail_side = None
        self._trail_extreme = None
        self._trail_stop = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast_ma.reset()
        self._slow_ma.reset()
        self._rsi.reset()
        self._reset_trail()
        self._exit_pending = False
        self._deferred_entry = None
