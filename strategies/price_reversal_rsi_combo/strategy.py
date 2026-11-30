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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "price-reversal-rsi-combo"


class WilderAverage:
    """Track the seeded running average used by Pine Script RSI."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Calculate RSI with Pine Script's Wilder moving averages."""

    def __init__(self, length: int) -> None:
        self.previous_close: float | None = None
        self.average_gain = WilderAverage(length)
        self.average_loss = WilderAverage(length)

    def update(self, close: float) -> float | None:
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        average_gain = self.average_gain.update(max(change, 0.0))
        average_loss = self.average_loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            return 100.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


@dataclass(frozen=True)
class ComboSignal:
    """Return the persistent component states and final target direction."""

    reversal_state: int
    rsi_state: int
    direction: int


class ComboSignalEngine:
    """Reproduce the completed-bar state transitions from the FMZ Pine source."""

    def __init__(
        self,
        *,
        stochastic_length: int,
        k_smoothing: int,
        d_length: int,
        reversal_level: float,
        rsi_length: int,
        oversold: float,
        overbought: float,
        reverse: bool,
    ) -> None:
        if oversold >= overbought:
            raise ValueError("oversold must be less than overbought")
        self.stochastic_length = stochastic_length
        self.k_smoothing = k_smoothing
        self.d_length = d_length
        self.reversal_level = reversal_level
        self.oversold = oversold
        self.overbought = overbought
        self.reverse = reverse
        self.highs: deque[float] = deque(maxlen=stochastic_length)
        self.lows: deque[float] = deque(maxlen=stochastic_length)
        self.closes: deque[float] = deque(maxlen=max(stochastic_length, 3))
        self.raw_stochastics: deque[float] = deque(maxlen=k_smoothing)
        self.fast_stochastics: deque[float] = deque(maxlen=d_length)
        self.rsi = PineRsi(rsi_length)
        self.reversal_state = 0
        self.rsi_state = 0

    def update(self, *, high: float, low: float, close: float) -> ComboSignal:
        self.highs.append(high)
        self.lows.append(low)
        self.closes.append(close)
        rsi_value = self.rsi.update(close)
        if rsi_value is not None:
            if rsi_value > self.overbought:
                self.rsi_state = 1
            elif rsi_value < self.oversold:
                self.rsi_state = -1

        fast = self._update_fast_stochastic(close)
        slow = self._update_slow_stochastic(fast)
        if fast is not None and slow is not None and len(self.closes) >= 3:
            two_bars_ago, previous_close, current_close = list(self.closes)[-3:]
            if (
                two_bars_ago < previous_close
                and current_close > previous_close
                and fast < slow
                and fast > self.reversal_level
            ):
                self.reversal_state = 1
            elif (
                two_bars_ago > previous_close
                and current_close < previous_close
                and fast > slow
                and fast < self.reversal_level
            ):
                self.reversal_state = -1

        direction = 0
        if self.reversal_state == self.rsi_state:
            direction = self.reversal_state
        if self.reverse:
            direction = -direction
        return ComboSignal(
            reversal_state=self.reversal_state,
            rsi_state=self.rsi_state,
            direction=direction,
        )

    def _update_fast_stochastic(self, close: float) -> float | None:
        if len(self.highs) < self.stochastic_length:
            return None
        price_range = max(self.highs) - min(self.lows)
        if price_range == 0.0:
            return None
        raw = 100.0 * (close - min(self.lows)) / price_range
        self.raw_stochastics.append(raw)
        if len(self.raw_stochastics) < self.k_smoothing:
            return None
        return sum(self.raw_stochastics) / self.k_smoothing

    def _update_slow_stochastic(self, fast: float | None) -> float | None:
        if fast is None:
            return None
        self.fast_stochastics.append(fast)
        if len(self.fast_stochastics) < self.d_length:
            return None
        return sum(self.fast_stochastics) / self.d_length


class PriceReversalRsiComboStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 436215 completed-bar strategy configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-MINUTE-LAST-EXTERNAL"
    stochastic_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    reversal_level: float = 50.0
    rsi_length: PositiveInt = 12
    oversold: float = 30.0
    overbought: float = 70.0
    reverse: bool = False
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00075065
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0009


class PriceReversalRsiComboStrategy(Strategy):
    """Trade only when the persistent reversal and RSI states agree.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the fixed one-unit
    ``order_quantity``). As in the port, a signal against an open position only closes it
    reduce-only; a new side opens on a later bar once flat with nothing pending. The
    disagreement close is kept; the source has no loss exit, so ``stop_loss_pct`` closes
    when a completed bar breaches that distance from the actual average entry (also after a
    restart); a net position without a strategy position record is closed. Risk exits latch
    until flat with nothing pending; stop cancels orders and closes reduce-only.
    """

    def __init__(self, config: PriceReversalRsiComboStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self.instrument: Instrument | None = None
        self.signal = ComboSignalEngine(
            stochastic_length=config.stochastic_length,
            k_smoothing=config.k_smoothing,
            d_length=config.d_length,
            reversal_level=config.reversal_level,
            rsi_length=config.rsi_length,
            oversold=config.oversold,
            overbought=config.overbought,
            reverse=config.reverse,
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal = self.signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending_orders():
            return

        if signal.direction == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (signal.direction == 1 and is_long) or (signal.direction == -1 and is_short):
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._submit_entry(
            OrderSide.BUY if signal.direction == 1 else OrderSide.SELL, bar.close.as_double(),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, side: OrderSide, price: float) -> bool:
        """Submit one managed market entry."""
        quantity = self._qty(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        return True

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
