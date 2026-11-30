from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-driven-bollinger-breakout-smc"


class MomentumDrivenBollingerBreakoutSmcConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 55
    bb_stddev: PositiveFloat = 2.0
    confirm_trend: bool = True
    order_block_length: PositiveInt = 20
    swing_length: PositiveInt = 12
    momentum_filter: bool = True
    momentum_body_percent: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 55
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.05
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.061


@dataclass(frozen=True)
class _SignalDecision:
    """Pure bar result consumed by order management."""

    entry_side: OrderSide | None
    exit_long: bool
    exit_short: bool


class _SignalState:
    """Stateful translation of the Pine calculations on daily bars."""

    def __init__(self, config: MomentumDrivenBollingerBreakoutSmcConfig) -> None:
        self.config = config
        self.bollinger = BollingerBands(config.bb_length, config.bb_stddev)
        self.closes: deque[float] = deque(maxlen=config.bb_length)
        self.highs: deque[float] = deque(maxlen=max(config.order_block_length, config.swing_length))
        self.lows: deque[float] = deque(maxlen=max(config.order_block_length, config.swing_length))
        self.previous_close: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None
        self.previous_basis: float | None = None
        self.market_structure_high: float | None = None
        self.market_structure_low: float | None = None

    def update(self, *, open_price: float, high: float, low: float, close: float) -> _SignalDecision:
        """Update all series and return entry and exit decisions for one closed bar."""
        prior_high = self.highs[-1] if self.highs else None
        prior_low = self.lows[-1] if self.lows else None
        swing_highs = list(self.highs)[-self.config.swing_length :]
        swing_lows = list(self.lows)[-self.config.swing_length :]
        if len(swing_highs) == self.config.swing_length and high > max(swing_highs):
            self.market_structure_high = prior_high
        if len(swing_lows) == self.config.swing_length and low < min(swing_lows):
            self.market_structure_low = prior_low

        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        self.bollinger.update_raw(close, close, close)

        ready = self.bollinger.initialized and len(self.closes) == self.config.bb_length
        basis = self.bollinger.middle if ready else None
        upper = self.bollinger.upper if ready else None
        lower = self.bollinger.lower if ready else None
        higher_trend = ready and close > (sum(self.closes) / self.config.bb_length)
        candle_range = high - low
        body_percentage = abs(close - open_price) / candle_range if candle_range > 0.0 else 0.0
        threshold = self.config.momentum_body_percent / 100.0
        long_momentum = body_percentage >= threshold and close > open_price
        short_momentum = body_percentage >= threshold and close < open_price

        crosses_upper = (
            ready
            and self.previous_close is not None
            and self.previous_upper is not None
            and close > upper
            and self.previous_close <= self.previous_upper
        )
        crosses_lower = (
            ready
            and self.previous_close is not None
            and self.previous_lower is not None
            and close < lower
            and self.previous_close >= self.previous_lower
        )
        shift_bullish = self.market_structure_high is not None and close > self.market_structure_high
        shift_bearish = self.market_structure_low is not None and close < self.market_structure_low
        long_condition = (
            crosses_upper
            and (not self.config.confirm_trend or higher_trend)
            and shift_bullish
            and (not self.config.momentum_filter or long_momentum)
        )
        short_condition = (
            crosses_lower
            and (not self.config.confirm_trend or not higher_trend)
            and shift_bearish
            and (not self.config.momentum_filter or short_momentum)
        )

        order_block_high = max(list(self.highs)[-self.config.order_block_length :])
        order_block_low = min(list(self.lows)[-self.config.order_block_length :])
        exit_long = (
            ready
            and self.previous_close is not None
            and self.previous_basis is not None
            and ((close < basis and self.previous_close >= self.previous_basis) or close < order_block_low * 0.99)
        )
        exit_short = (
            ready
            and self.previous_close is not None
            and self.previous_basis is not None
            and ((close > basis and self.previous_close <= self.previous_basis) or close > order_block_high * 1.01)
        )

        self.previous_close = close
        self.previous_upper = upper
        self.previous_lower = lower
        self.previous_basis = basis
        entry_side = OrderSide.BUY if long_condition else OrderSide.SELL if short_condition else None
        return _SignalDecision(entry_side=entry_side, exit_long=exit_long, exit_short=exit_short)

    def reset(self) -> None:
        self.bollinger.reset()
        self.closes.clear()
        self.highs.clear()
        self.lows.clear()
        self.previous_close = None
        self.previous_upper = None
        self.previous_lower = None
        self.previous_basis = None
        self.market_structure_high = None
        self.market_structure_low = None


class MomentumDrivenBollingerBreakoutSmc(Strategy):
    """Daily Bollinger breakout strategy with structure and momentum confirmation.

    Strategy Refactor V3: the source ``risk_percent`` of account balance (a plain
    notional share, not a stop-distance risk) is replaced by the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy 5% maps
    to ``order_fraction`` 0.05 at venue leverage 1). The source reversal already
    closes first; the queued opposite entry now opens only when
    ``on_position_closed`` proves the account flat with nothing pending. An added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price,
    then latches (cancel open orders, keep closing) until flat with nothing
    pending. A net position without a strategy position record (for example
    after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, guarded reversal
    entry, stop_loss_pct loss exit and exit latch; ``risk_percent`` removed.
    """

    def __init__(self, config: MomentumDrivenBollingerBreakoutSmcConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signals = _SignalState(config)
        self._pending_reversal: OrderSide | None = None
        self._pending_reversal_price: float | None = None
        self._exit_pending = False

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
            self._update_signals(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        decision = self._update_signals(bar)
        self._trade(bar, decision)

    def _trade(self, bar: Bar, decision: _SignalDecision) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            self._pending_reversal = None
            self._pending_reversal_price = None
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return

        opposite_entry = (
            (is_long and decision.entry_side == OrderSide.SELL)
            or (is_short and decision.entry_side == OrderSide.BUY)
        )
        if opposite_entry:
            self._pending_reversal = decision.entry_side
            self._pending_reversal_price = bar.close.as_double()
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (is_long and decision.exit_long) or (is_short and decision.exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if not is_long and not is_short and decision.entry_side is not None:
            self._enter(decision.entry_side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Submit the queued opposite entry once the reversal close leaves the account flat."""
        if event.instrument_id != self.config.instrument_id:
            return
        if self._pending_reversal is None or self._pending_reversal_price is None:
            return
        side = self._pending_reversal
        price = self._pending_reversal_price
        self._pending_reversal = None
        self._pending_reversal_price = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _update_signals(self, bar: Bar) -> _SignalDecision:
        return self.signals.update(
            open_price=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._pending_reversal = None
        self._pending_reversal_price = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.signals.reset()
        self._pending_reversal = None
        self._pending_reversal_price = None
        self._exit_pending = False
