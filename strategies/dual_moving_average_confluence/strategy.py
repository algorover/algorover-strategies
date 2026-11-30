from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-confluence"


class RibbonSignal:
    """Track the four source EMAs and their consecutive expansion counts."""

    def __init__(
        self,
        fast_lower_length: int,
        fast_upper_length: int,
        slow_lower_length: int,
        slow_upper_length: int,
    ) -> None:
        self._fast_lower = ExponentialMovingAverage(fast_lower_length)
        self._fast_upper = ExponentialMovingAverage(fast_upper_length)
        self._slow_lower = ExponentialMovingAverage(slow_lower_length)
        self._slow_upper = ExponentialMovingAverage(slow_upper_length)
        self._previous_ribbon_spread: float | None = None
        self._previous_fast_spread: float | None = None
        self._previous_slow_spread: float | None = None
        self._ribbon_up_count = 0
        self._fast_up_count = 0
        self._slow_up_count = 0

    @property
    def initialized(self) -> bool:
        return all(
            indicator.initialized
            for indicator in (
                self._fast_lower,
                self._fast_upper,
                self._slow_lower,
                self._slow_upper,
            )
        )

    def update(self, close: float) -> bool:
        """Return whether all three bullish spreads expanded for at least two bars."""
        self._fast_lower.update_raw(close)
        self._fast_upper.update_raw(close)
        self._slow_lower.update_raw(close)
        self._slow_upper.update_raw(close)
        if not self.initialized:
            return False

        fast_lower = float(self._fast_lower.value)
        fast_upper = float(self._fast_upper.value)
        slow_lower = float(self._slow_lower.value)
        slow_upper = float(self._slow_upper.value)
        ribbon_spread = (fast_lower + fast_upper - slow_lower - slow_upper) / 2.0
        fast_spread = fast_lower - fast_upper
        slow_spread = slow_lower - slow_upper

        self._ribbon_up_count = self._next_up_count(
            ribbon_spread,
            self._previous_ribbon_spread,
            self._ribbon_up_count,
        )
        self._fast_up_count = self._next_up_count(
            fast_spread,
            self._previous_fast_spread,
            self._fast_up_count,
        )
        self._slow_up_count = self._next_up_count(
            slow_spread,
            self._previous_slow_spread,
            self._slow_up_count,
        )
        self._previous_ribbon_spread = ribbon_spread
        self._previous_fast_spread = fast_spread
        self._previous_slow_spread = slow_spread
        return min(self._ribbon_up_count, self._fast_up_count, self._slow_up_count) >= 2

    @staticmethod
    def _next_up_count(value: float, previous: float | None, count: int) -> int:
        if previous is not None and value > 0.0 and value > previous:
            return count + 1
        return 0


class DualMovingAverageConfluenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    anchor_multiplier: int = 0
    fast_lower_length: PositiveInt = 5
    fast_upper_length: PositiveInt = 25
    slow_lower_length: PositiveInt = 28
    slow_upper_length: PositiveInt = 72
    trailing_stop_pct: PositiveFloat = 3.0
    take_profit_activation_pct: PositiveFloat = 3.0
    trailing_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 3.0
    use_trailing_stop: bool = True
    use_take_profit: bool = True
    use_stop_loss: bool = False
    hard_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualMovingAverageConfluence(Strategy):
    """Long-only dual EMA ribbon strategy with source-equivalent trailing exits.

    FMZ strategy 440458 uses four close-price EMAs on one-hour bars. A long signal
    occurs only when the fast-versus-slow average spread and both ribbon spreads
    are positive and expanding for two consecutive bars. Its default Renko flag
    makes risk management use candle-body extrema, without constructing Renko bars.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (current
    equity, gross position and reserved opening orders). The source exits are
    optional flags (its fixed stop is off by default), so an always-on
    ``hard_stop_loss_pct`` loss exit closes reduce-only when a completed bar low
    breaches the percentage below the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DualMovingAverageConfluenceConfig) -> None:
        super().__init__(config)
        if not 0 <= config.anchor_multiplier <= 1440:
            raise ValueError("anchor_multiplier must be between 0 and 1440")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.hard_stop_loss_pct < 100:
            raise ValueError("hard_stop_loss_pct must be at least 0.1 and below 100")
        if config.trailing_profit_pct > config.take_profit_activation_pct:
            raise ValueError(
                "trailing_profit_pct must be <= take_profit_activation_pct",
            )
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = self._new_signal()
        self._signal_active = False
        self._entry_price = 0.0
        self._highest_body = 0.0
        self._exit_pending = False

    def _new_signal(self) -> RibbonSignal:
        multiplier = self.config.anchor_multiplier if self.config.anchor_multiplier > 0 else 1
        return RibbonSignal(
            int(self.config.fast_lower_length) * multiplier,
            int(self.config.fast_upper_length) * multiplier,
            int(self.config.slow_lower_length) * multiplier,
            int(self.config.slow_upper_length) * multiplier,
        )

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
            self._advance_signal(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_entry = self._advance_signal(bar.close.as_double())
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        stop_hit = (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit():
                self._entry_price = 0.0
                self._highest_body = 0.0
                return
            is_long = False
        if self._has_pending():
            return

        body_high = max(bar.open.as_double(), bar.close.as_double())
        body_low = min(bar.open.as_double(), bar.close.as_double())
        if is_long:
            self._highest_body = max(self._highest_body, body_high)
            if not long_entry and self._long_exit(body_low):
                self._flatten()
                return

        if long_entry and not is_long:
            close = bar.close.as_double()
            self._enter(close)
            self._entry_price = close
            self._highest_body = body_high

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
        pct = float(self.config.hard_stop_loss_pct)
        # Scaled by 100 so an exact boundary touch is not lost to float rounding.
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance_signal(self, close: float) -> bool:
        active = self._signal.update(close)
        entry = active and not self._signal_active
        self._signal_active = active
        return entry

    def _long_exit(self, body_low: float) -> bool:
        if self.config.use_stop_loss:
            stop = self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if body_low <= stop:
                return True
        if self.config.use_trailing_stop:
            trailing_stop = self._highest_body * (
                1.0 - float(self.config.trailing_stop_pct) / 100.0
            )
            if body_low <= trailing_stop:
                return True
        if self.config.use_take_profit:
            activation = self._entry_price * (
                1.0 + float(self.config.take_profit_activation_pct) / 100.0
            )
            profit_trail = self._highest_body * (
                1.0 - float(self.config.trailing_profit_pct) / 100.0
            )
            if self._highest_body >= activation and body_low <= profit_trail:
                return True
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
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


    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self._highest_body = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._signal = self._new_signal()
        self._signal_active = False
        self._entry_price = 0.0
        self._highest_body = 0.0
