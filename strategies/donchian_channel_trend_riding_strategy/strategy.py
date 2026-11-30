from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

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


@dataclass(frozen=True)
class _SignalState:
    """Indicator values produced after a completed source bar."""

    upper: float
    lower: float
    basis: float
    ema: float
    close: float


STRATEGY_SLUG = "donchian-channel-trend-riding-strategy"


class DonchianChannelTrendRidingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 20
    ema_period: PositiveInt = 200
    long_entry_rule: str = "higher_high"
    short_entry_rule: str = "lower_low"
    warmup_days: PositiveInt = 9
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DonchianChannelTrendRidingStrategy(Strategy):
    """EMA-filtered Donchian stop-entry strategy with channel-edge exits.

    This is a bar-based port of FMZ strategy 442870. A qualifying completed bar
    creates or updates a persistent stop-entry level. The following bars test
    that level against their high or low. An open long exits at the most recent
    lower channel, while an open short exits at the most recent upper channel.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot at
    the signal bar close (the source fixed ``trade_size`` of 1 BTC becomes
    ``order_fraction``). An entry against an open position closes it
    reduce-only first and opens only once ``on_position_closed`` proves the
    account flat with nothing pending (same bar only). Channel-edge exits, and
    any actual position the strategy is not tracking, cancel open orders and
    close reduce-only through a latch that repeats until actually flat with no
    pending orders; no entry is evaluated on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal, untracked-position exit and exit latch.
    """

    def __init__(self, config: DonchianChannelTrendRidingStrategyConfig) -> None:
        super().__init__(config)
        if config.long_entry_rule not in {"higher_high", "basis"}:
            raise ValueError("long_entry_rule must be 'higher_high' or 'basis'")
        if config.short_entry_rule not in {"lower_low", "basis"}:
            raise ValueError("short_entry_rule must be 'lower_low' or 'basis'")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._highs: deque[float] = deque(maxlen=int(config.channel_length))
        self._lows: deque[float] = deque(maxlen=int(config.channel_length))
        self._ema_seed: deque[float] = deque(maxlen=int(config.ema_period))
        self._ema: float | None = None
        self._bars_seen = 0
        self._long_entry_stop: float | None = None
        self._short_entry_stop: float | None = None
        self._long_exit_stop: float | None = None
        self._short_exit_stop: float | None = None
        self._position = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar) or data.bar_type != self.signal_bar_type:
            return
        state = self._advance(data)
        if state is not None:
            self._refresh_orders(state)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        open_price = bar.open.as_double()
        close = bar.close.as_double()

        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._position == 0 and self._in_position():
            # Actual position the strategy is not tracking (restart, external, failed close).
            self._exit_pending = True
        if not (self._exit_pending and self._latch_exit()):
            self._process_prior_stops(high=high, low=low, open_price=open_price, close=close)
        state = self._advance(bar)
        if state is not None:
            self._refresh_orders(state)

    def _advance(self, bar: Bar) -> _SignalState | None:
        """Advance indicators and return values for one completed bar."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._bars_seen += 1
        self._highs.append(high)
        self._lows.append(low)

        period = int(self.config.ema_period)
        if self._ema is None:
            self._ema_seed.append(close)
            if len(self._ema_seed) == period:
                self._ema = sum(self._ema_seed) / period
        else:
            alpha = 2.0 / (period + 1.0)
            self._ema = alpha * close + (1.0 - alpha) * self._ema

        length = int(self.config.channel_length)
        if (
            self._ema is None
            or len(self._highs) < length
            or self._bars_seen <= length
        ):
            return None
        upper = max(self._highs)
        lower = min(self._lows)
        return _SignalState(
            upper=upper,
            lower=lower,
            basis=(upper + lower) / 2.0,
            ema=self._ema,
            close=close,
        )

    def _refresh_orders(self, state: _SignalState) -> None:
        """Update Pine-style persistent entry stops and active exit stops."""

        if state.close > state.ema:
            self._long_entry_stop = (
                state.basis
                if self.config.long_entry_rule == "basis"
                else state.upper
            )
        if state.close < state.ema:
            self._short_entry_stop = (
                state.basis
                if self.config.short_entry_rule == "basis"
                else state.lower
            )

        if self._position > 0:
            self._long_exit_stop = state.lower
            self._short_exit_stop = None
        elif self._position < 0:
            self._short_exit_stop = state.upper
            self._long_exit_stop = None
        else:
            self._long_exit_stop = None
            self._short_exit_stop = None

    def _process_prior_stops(
        self,
        *,
        high: float,
        low: float,
        open_price: float,
        close: float,
    ) -> None:
        """Evaluate levels created by earlier bars before using the current bar."""

        if self._position > 0 and self._long_exit_stop is not None:
            if low <= self._long_exit_stop:
                self._flatten()
        elif self._position < 0 and self._short_exit_stop is not None:
            if high >= self._short_exit_stop:
                self._flatten()
        if self._exit_pending:
            # No entry while a risk exit is still working.
            return

        long_hit = self._long_entry_stop is not None and high >= self._long_entry_stop
        short_hit = self._short_entry_stop is not None and low <= self._short_entry_stop
        if long_hit and short_hit:
            # TradingView's historical broker emulator visits the nearer extreme first.
            midpoint = (high + low) / 2.0
            if open_price >= midpoint:
                self._enter(OrderSide.SELL, close)
                self._short_entry_stop = None
            else:
                self._enter(OrderSide.BUY, close)
                self._long_entry_stop = None
        elif long_hit:
            self._enter(OrderSide.BUY, close)
            self._long_entry_stop = None
        elif short_hit:
            self._enter(OrderSide.SELL, close)
            self._short_entry_stop = None

    def _enter(self, side: OrderSide, price: float) -> None:
        target = 1 if side == OrderSide.BUY else -1
        if self._position == target:
            return
        if self._in_position():
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._position = 0
            self._long_exit_stop = None
            self._short_exit_stop = None
            return
        if self._has_pending():
            return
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
        self._position = target

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self._in_position():
            return
        self._enter(side, price)

    def _flatten(self) -> None:
        if self._position == 0:
            return
        self._latch_exit()
        self._position = 0
        self._long_exit_stop = None
        self._short_exit_stop = None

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _in_position(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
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
        self._highs.clear()
        self._lows.clear()
        self._ema_seed.clear()
        self._ema = None
        self._bars_seen = 0
        self._long_entry_stop = None
        self._short_entry_stop = None
        self._long_exit_stop = None
        self._short_exit_stop = None
        self._position = 0
        self._exit_pending = False
        self._deferred_entry = None
