from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-stoch-pivot-reversal-flip"


def _stoch_k(close: float, highs: tuple[float, ...], lows: tuple[float, ...]) -> float | None:
    if not highs:
        return None
    highest = max(highs)
    lowest = min(lows)
    if highest == lowest:
        return None
    return 100.0 * (close - lowest) / (highest - lowest)


class _DailyPivotTracker:
    """Pine ``pivothigh/pivotlow(3,3)`` on daily bars with forward-filled levels."""

    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.pivot_high: float | None = None
        self.pivot_low: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        if highs[center] >= max(highs[:center] + highs[center + 1 :]):
            self.pivot_high = highs[center]
        if lows[center] <= min(lows[:center] + lows[center + 1 :]):
            self.pivot_low = lows[center]

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.pivot_high = None
        self.pivot_low = None


class RsiStochPivotReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    pivot_left: PositiveInt = 3
    pivot_right: PositiveInt = 3
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    stoch_k_length: PositiveInt = 14
    stoch_d_length: PositiveInt = 3
    stoch_overbought: PositiveFloat = 80.0
    stoch_oversold: PositiveFloat = 20.0
    exit_midline: PositiveFloat = 50.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiStochPivotReversalFlip(Strategy):
    """RSI and stochastic extremes gated by daily pivot support/resistance.

    FMZ index 3923 (Multi-Indicator-Dynamic-Trend-Prediction-Trading-System.md).
    Long when RSI below 30, stoch %K below 20, and close above last daily pivot low;
    short mirrored with pivot high. Exit when RSI or %K cross the 50 midline.
    Source ``period: 1h`` with daily ``request.security`` pivots.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry, then latches until flat
    with nothing pending.
    """

    def __init__(self, config: RsiStochPivotReversalFlipConfig) -> None:
        super().__init__(config)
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
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._stoch_highs: deque[float] = deque(maxlen=int(config.stoch_k_length))
        self._stoch_lows: deque[float] = deque(maxlen=int(config.stoch_k_length))
        self._k_values: deque[float] = deque(maxlen=int(config.stoch_d_length))
        self._pivots = _DailyPivotTracker(int(config.pivot_left), int(config.pivot_right))
        self._k_value = 50.0
        self._d_value = 50.0
        self._k_ready = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.signal_bar_type, self.daily_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._pivots.update(data.high.as_double(), data.low.as_double())
        if data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._pivots.update(bar.high.as_double(), bar.low.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        long_entry, short_entry, exit_long, exit_short = signals
        if (exit_long and is_long) or (exit_short and is_short):
            # Source exit; an opposite entry on the same bar opens only once flat.
            if is_long and short_entry:
                self._deferred_entry = (OrderSide.SELL, close)
            elif is_short and long_entry:
                self._deferred_entry = (OrderSide.BUY, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._rsi.update_raw(close)
        self._stoch_highs.append(high)
        self._stoch_lows.append(low)
        if not self._rsi.initialized:
            return None
        if len(self._stoch_highs) < int(self.config.stoch_k_length):
            return None
        k_raw = _stoch_k(close, tuple(self._stoch_highs), tuple(self._stoch_lows))
        if k_raw is None:
            return None
        self._k_values.append(k_raw)
        self._k_value = k_raw
        if len(self._k_values) >= int(self.config.stoch_d_length):
            self._d_value = sum(self._k_values) / len(self._k_values)
            self._k_ready = True
        if not self._k_ready:
            return None
        rsi = float(self._rsi.value) * 100.0
        pivot_low = self._pivots.pivot_low if self._pivots.pivot_low is not None else 0.0
        pivot_high = self._pivots.pivot_high if self._pivots.pivot_high is not None else 0.0
        long_entry = (
            trade
            and rsi < float(self.config.rsi_oversold)
            and self._k_value < float(self.config.stoch_oversold)
            and close > pivot_low
        )
        short_entry = (
            trade
            and rsi > float(self.config.rsi_overbought)
            and self._k_value > float(self.config.stoch_overbought)
            and close < pivot_high
        )
        mid = float(self.config.exit_midline)
        exit_long = trade and (rsi > mid or self._k_value > mid)
        exit_short = trade and (rsi < mid or self._k_value < mid)
        if not trade:
            return False, False, False, False
        return long_entry, short_entry, exit_long, exit_short

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._stoch_highs.clear()
        self._k_values.clear()
        self._k_ready = False
        self._pivots.reset()
        self._exit_pending = False
        self._deferred_entry = None
