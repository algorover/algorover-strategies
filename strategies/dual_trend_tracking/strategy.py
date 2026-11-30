from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Sma:
    """Small rolling mean used to reproduce Pine's nested SMA calls."""

    def __init__(self, period: int) -> None:
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self._values.maxlen:
            return None
        return sum(self._values) / len(self._values)

    def reset(self) -> None:
        self._values.clear()


class _DualTrendSignals:
    """Stateful, bar-by-bar equivalent of the two persistent Pine signals."""

    def __init__(
        self,
        *,
        reversal_length: int,
        k_smoothing: int,
        d_length: int,
        level: float,
        oo_length: int,
        buy_band: float,
        sell_band: float,
        reverse: bool,
    ) -> None:
        self.reversal_length = reversal_length
        self.oo_length = oo_length
        self.level = level
        self.buy_band = buy_band
        self.sell_band = sell_band
        self.reverse = reverse
        max_history = max(reversal_length, oo_length + 1, 3)
        self._closes: deque[float] = deque(maxlen=max_history)
        self._highs: deque[float] = deque(maxlen=max(reversal_length, oo_length))
        self._lows: deque[float] = deque(maxlen=max(reversal_length, oo_length))
        self._fast_sma = _Sma(k_smoothing)
        self._slow_sma = _Sma(d_length)
        self._reversal_position = 0
        self._oo_position = 0

    @staticmethod
    def _stochastic(
        close: float,
        highs: list[float],
        lows: list[float],
        length: int,
    ) -> float | None:
        if len(highs) < length or len(lows) < length:
            return None
        window_high = max(highs[-length:])
        window_low = min(lows[-length:])
        if window_high == window_low:
            return 0.0
        return 100.0 * (close - window_low) / (window_high - window_low)

    def update(self, high: float, low: float, close: float) -> int | None:
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        closes = list(self._closes)
        highs = list(self._highs)
        lows = list(self._lows)

        reversal_k = self._stochastic(close, highs, lows, self.reversal_length)
        fast = self._fast_sma.update(reversal_k) if reversal_k is not None else None
        slow = self._slow_sma.update(fast) if fast is not None else None
        if fast is not None and slow is not None and len(closes) >= 3:
            if (
                closes[-3] < closes[-2]
                and close > closes[-2]
                and fast < slow
                and fast > self.level
            ):
                self._reversal_position = 1
            elif (
                closes[-3] > closes[-2]
                and close < closes[-2]
                and fast > slow
                and fast < self.level
            ):
                self._reversal_position = -1

        oo_k = self._stochastic(close, highs, lows, self.oo_length)
        if oo_k is not None and len(closes) > self.oo_length:
            reference_close = closes[-(self.oo_length + 1)]
            n_res = oo_k / 100.0 if close > reference_close else (100.0 - oo_k) / 100.0
            if n_res < self.sell_band:
                self._oo_position = -1
            elif n_res > self.buy_band:
                self._oo_position = 1

        if reversal_k is None or fast is None or slow is None or oo_k is None:
            return None
        combined = self._reversal_position if self._reversal_position == self._oo_position else 0
        return -combined if self.reverse else combined

    def reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._fast_sma.reset()
        self._slow_sma.reset()
        self._reversal_position = 0
        self._oo_position = 0


STRATEGY_SLUG = "dual-trend-tracking"


class DualTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    oo_length: PositiveInt = 10
    buy_band: PositiveFloat = 0.92
    sell_band: PositiveFloat = 0.5
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualTrendTracking(Strategy):
    """Daily dual confirmation strategy ported from FMZ strategy 427985.

    The reversal and overbought/oversold components retain their last non-neutral
    state independently. A position exists only while both component states agree.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversal closes the open position reduce-only first and
    defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average
    entry price, then latches (cancel open orders, keep closing) until flat with nothing
    pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.0 < config.buy_band <= 1.0:
            raise ValueError("buy_band must be in (0, 1]")
        if not 0.0 < config.sell_band <= 1.0:
            raise ValueError("sell_band must be in (0, 1]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _DualTrendSignals(
            reversal_length=int(config.reversal_length),
            k_smoothing=int(config.k_smoothing),
            d_length=int(config.d_length),
            level=float(config.level),
            oo_length=int(config.oo_length),
            buy_band=float(config.buy_band),
            sell_band=float(config.sell_band),
            reverse=config.reverse,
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> int | None:
        signal = self._signals.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if trade:
            self._trade(signal, bar)
        return signal

    def _trade(self, signal: int | None, bar: Bar) -> None:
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
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        if signal == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        target_side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        already_target = is_long if signal == 1 else is_short
        if already_target:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (target_side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(target_side, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._exit_pending = False
        self._deferred_entry = None
        self._signals.reset()
