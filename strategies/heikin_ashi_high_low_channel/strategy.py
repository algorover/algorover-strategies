from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import Literal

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



STRATEGY_SLUG = "heikin-ashi-high-low-channel"


ChannelSignal = Literal["ENTER_LONG", "EXIT_LONG"]


def channel_signal(close: float, upper: float, lower: float) -> ChannelSignal | None:
    """Return the source action for a completed bar, with entry checked first."""
    if close > upper:
        return "ENTER_LONG"
    if close < lower:
        return "EXIT_LONG"
    return None


class _HeikinAshiChannel:
    """Build Heikin-Ashi bars and rolling high/low means from completed bars."""

    def __init__(self, high_period: int, low_period: int, use_heikin_ashi: bool) -> None:
        self.high_period = high_period
        self.low_period = low_period
        self.use_heikin_ashi = use_heikin_ashi
        self._highs: deque[float] = deque(maxlen=high_period)
        self._lows: deque[float] = deque(maxlen=low_period)
        self._previous_ha_open: float | None = None
        self._previous_ha_close: float | None = None
        self.close = 0.0
        self.upper = 0.0
        self.lower = 0.0

    @property
    def initialized(self) -> bool:
        """Return whether both source simple moving averages are ready."""
        return len(self._highs) == self.high_period and len(self._lows) == self.low_period

    def update_raw(self, open_: float, high: float, low: float, close: float) -> None:
        """Update the channel and expose the close, upper, and lower values."""
        ha_close = (open_ + high + low + close) / 4.0
        if self._previous_ha_open is None or self._previous_ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._previous_ha_open + self._previous_ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        self._previous_ha_open = ha_open
        self._previous_ha_close = ha_close

        source_high = ha_high if self.use_heikin_ashi else high
        source_low = ha_low if self.use_heikin_ashi else low
        self.close = ha_close if self.use_heikin_ashi else close
        self._highs.append(source_high)
        self._lows.append(source_low)
        self.upper = sum(self._highs) / len(self._highs)
        self.lower = sum(self._lows) / len(self._lows)

    def reset(self) -> None:
        """Clear rolling values and recursive Heikin-Ashi state."""
        self._highs.clear()
        self._lows.clear()
        self._previous_ha_open = None
        self._previous_ha_close = None
        self.close = 0.0
        self.upper = 0.0
        self.lower = 0.0


class HeikinAshiHighLowChannelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the FMZ 432880 input defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    high_ma_period: PositiveInt = 5
    low_ma_period: PositiveInt = 5
    use_heikin_ashi: bool = True
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.061146
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class HeikinAshiHighLowChannel(Strategy):
    """Trade the long-only completed-bar channel lifecycle from FMZ 432880.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (the legacy fixed 100-unit quantity maps to
    ``order_fraction``). The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: HeikinAshiHighLowChannelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.indicator = _HeikinAshiChannel(
            int(config.high_ma_period),
            int(config.low_ma_period),
            bool(config.use_heikin_ashi),
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicator(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        self._update_indicator(bar)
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
        if not self.indicator.initialized or self._has_pending():
            return

        signal = channel_signal(
            self.indicator.close,
            self.indicator.upper,
            self.indicator.lower,
        )
        if signal == "ENTER_LONG" and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())
        elif signal == "EXIT_LONG" and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _update_indicator(self, bar: Bar) -> None:
        """Feed one completed source-timeframe bar into the channel."""
        self.indicator.update_raw(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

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
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._exit_pending = False
