from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "tma-legacy"


def _is_pivot(values: list[float], left: int, right: int, find_low: bool) -> bool:
    """Return whether the right-offset candidate is a strict local pivot."""
    required = left + right + 1
    if len(values) < required:
        return False
    window = values[-required:]
    candidate = window[left]
    neighbors = window[:left] + window[left + 1 :]
    if find_low:
        return all(candidate < value for value in neighbors)
    return all(candidate > value for value in neighbors)


def _hidden_divergence(
    previous: tuple[int, float, float] | None,
    current_index: int,
    oscillator: float,
    price: float,
    range_lower: int,
    range_upper: int,
    bullish: bool,
) -> bool:
    """Return the source hidden-divergence signal for two confirmed pivots."""
    if previous is None:
        return False
    previous_index, previous_oscillator, previous_price = previous
    bars_since_shifted_pivot = current_index - previous_index - 1
    if not range_lower <= bars_since_shifted_pivot <= range_upper:
        return False
    if bullish:
        return price > previous_price and oscillator < previous_oscillator
    return price < previous_price and oscillator > previous_oscillator


class TmaLegacyStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_mode: str = "RSI Divergence"
    rsi_source: str = "close"
    rsi_normal_length: PositiveInt = 14
    rsi_smoothed_length: PositiveInt = 40
    rsi_smoothed_ma_length: PositiveInt = 40
    rsi_momentum_length: PositiveInt = 5
    smooth_rsi_ma_length: PositiveInt = 34
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    adx_threshold: int = 15
    stochastic_k: PositiveInt = 5
    momentum_length: PositiveInt = 5
    stochastic_rsi_length: PositiveInt = 5
    stochastic_length: PositiveInt = 34
    momentum_smma_length: PositiveInt = 25
    pivot_right: PositiveInt = 5
    pivot_left: PositiveInt = 5
    range_upper: PositiveInt = 60
    range_lower: PositiveInt = 5
    enable_regular_bullish: bool = True
    enable_hidden_bullish: bool = True
    enable_regular_bearish: bool = True
    enable_hidden_bearish: bool = True
    warmup_days: PositiveInt = 12
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.25


class TmaLegacyStrategy(Strategy):
    """Hidden RSI-divergence reversal strategy migrated from FMZ 362083.

    The source submits long entries only for hidden bullish divergence and
    short entries only for hidden bearish divergence. Regular divergence flags
    are visual alerts and do not place orders. The momentum display produces no
    divergence oscillator in the source, so it deliberately produces no trades.
    An opposite hidden signal reverses the current net position; the source has no
    independent stop-loss or take-profit rule.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot. The source fixed
    ``trade_size`` 1 ETH maps to ``order_fraction`` 0.186057 of ``initial_capital`` 10000 at
    leverage 1 (median ETHUSDT daily close 1860.57 over 2026-05-22..2026-08-20). A
    reversal closes reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat. Added loss exit (not in the source): a
    completed-bar breach of ``stop_loss_pct`` from the actual average fill cancels open
    orders and closes reduce-only through a persistent latch until flat with nothing
    pending; a position without a strategy record is closed the same way.
    """

    _MODES = {"RSI Divergence", "RSI Smoothed", "RSI Momentum"}
    _SOURCES = {"close", "high", "low", "open", "hl2", "hlc3", "hlcc4", "ohlc4"}

    def __init__(self, config: TmaLegacyStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.rsi_mode not in self._MODES:
            raise ValueError("rsi_mode is not supported by the source")
        if config.rsi_source not in self._SOURCES:
            raise ValueError("rsi_source is not supported by the source")
        if config.range_lower > config.range_upper:
            raise ValueError("range_lower must not exceed range_upper")

        self.instrument: Instrument | None = None
        self._normal_rsi = RelativeStrengthIndex(
            int(config.rsi_normal_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._smoothed_rsi = RelativeStrengthIndex(
            int(config.rsi_smoothed_length),
            ma_type=MovingAverageType.WILDER,
        )
        window_size = int(config.pivot_left + config.pivot_right + 1)
        self._oscillator_window: deque[float] = deque(maxlen=window_size)
        self._low_window: deque[float] = deque(maxlen=window_size)
        self._high_window: deque[float] = deque(maxlen=window_size)
        self._oscillator_bar_index = -1
        self._previous_low_pivot: tuple[int, float, float] | None = None
        self._previous_high_pivot: tuple[int, float, float] | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        hidden_bullish, hidden_bearish = signals
        if hidden_bullish and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif hidden_bearish and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        source = self._source_value(bar)
        self._normal_rsi.update_raw(source)
        self._smoothed_rsi.update_raw(bar.close.as_double())

        if self.config.rsi_mode == "RSI Momentum":
            return None
        indicator = (
            self._normal_rsi
            if self.config.rsi_mode == "RSI Divergence"
            else self._smoothed_rsi
        )
        if not indicator.initialized:
            return None

        self._oscillator_bar_index += 1
        self._oscillator_window.append(float(indicator.value))
        self._low_window.append(bar.low.as_double())
        self._high_window.append(bar.high.as_double())
        return self._detect_hidden_divergences()

    def _detect_hidden_divergences(self) -> tuple[bool, bool]:
        oscillator_values = list(self._oscillator_window)
        left = int(self.config.pivot_left)
        right = int(self.config.pivot_right)
        if len(oscillator_values) < left + right + 1:
            return False, False

        candidate_index = self._oscillator_bar_index - right
        candidate_oscillator = oscillator_values[left]
        candidate_low = list(self._low_window)[left]
        candidate_high = list(self._high_window)[left]
        hidden_bullish = False
        hidden_bearish = False

        if _is_pivot(oscillator_values, left, right, find_low=True):
            hidden_bullish = self.config.enable_hidden_bullish and _hidden_divergence(
                self._previous_low_pivot,
                candidate_index,
                candidate_oscillator,
                candidate_low,
                int(self.config.range_lower),
                int(self.config.range_upper),
                bullish=True,
            )
            self._previous_low_pivot = (
                candidate_index,
                candidate_oscillator,
                candidate_low,
            )

        if _is_pivot(oscillator_values, left, right, find_low=False):
            hidden_bearish = self.config.enable_hidden_bearish and _hidden_divergence(
                self._previous_high_pivot,
                candidate_index,
                candidate_oscillator,
                candidate_high,
                int(self.config.range_lower),
                int(self.config.range_upper),
                bullish=False,
            )
            self._previous_high_pivot = (
                candidate_index,
                candidate_oscillator,
                candidate_high,
            )

        return hidden_bullish, hidden_bearish

    def _source_value(self, bar: Bar) -> float:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source = self.config.rsi_source
        if source == "open":
            return open_price
        if source == "high":
            return high
        if source == "low":
            return low
        if source == "hl2":
            return (high + low) / 2.0
        if source == "hlc3":
            return (high + low + close) / 3.0
        if source == "hlcc4":
            return (high + low + (2.0 * close)) / 4.0
        if source == "ohlc4":
            return (open_price + high + low + close) / 4.0
        return close

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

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
        return True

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._normal_rsi.reset()
        self._smoothed_rsi.reset()
        self._oscillator_window.clear()
        self._low_window.clear()
        self._high_window.clear()
        self._oscillator_bar_index = -1
        self._previous_low_pivot = None
        self._previous_high_pivot = None
        self._exit_pending = False
        self._deferred_entry = None
