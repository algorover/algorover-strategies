from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-bollinger-quant-options"


class DualBollingerQuantOptionsConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the executable FMZ strategy inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb1_length: PositiveInt = 20
    bb1_stddev: PositiveFloat = 2.0
    bb2_length: PositiveInt = 20
    bb2_stddev: PositiveFloat = 3.0
    rsi_length: PositiveInt = 14
    buy_rsi_threshold: float = 20.0
    sell_rsi_threshold: float = 80.0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _PineBollinger:
    """Rolling population-deviation bands matching Pine's SMA construction."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.length = length
        self.multiplier = multiplier
        self._values: deque[float] = deque(maxlen=length)
        self.middle: float | None = None
        self.upper: float | None = None
        self.lower: float | None = None

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.length

    def update(self, value: float) -> None:
        self._values.append(value)
        if not self.initialized:
            return
        mean = sum(self._values) / self.length
        variance = sum((item - mean) ** 2 for item in self._values) / self.length
        deviation = self.multiplier * sqrt(variance)
        self.middle = mean
        self.upper = mean + deviation
        self.lower = mean - deviation

    def reset(self) -> None:
        self._values.clear()
        self.middle = None
        self.upper = None
        self.lower = None


class _PineRsi:
    """Wilder RSI with an SMA seed followed by Pine-compatible RMA updates."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._previous: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self._previous is None:
            self._previous = value
            return
        change = value - self._previous
        self._previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return
            self._average_gain = sum(self._seed_gains) / self.length
            self._average_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._average_gain = (self._average_gain * weight + gain) / self.length
            self._average_loss = (self._average_loss * weight + loss) / self.length
        self.value = self._rsi(self._average_gain, self._average_loss)

    @staticmethod
    def _rsi(average_gain: float, average_loss: float) -> float:
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 50.0
        if average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + average_gain / average_loss)

    def reset(self) -> None:
        self._previous = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self.value = None


class DualBollingerQuantOptions(Strategy):
    """Enter mean-reversion positions after extreme band and RSI closes.

    Despite the source name this trades one perpetual instrument only (no options or
    multi-leg orders). Opening orders go only through the shared managed capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed one-unit order maps to
    ``order_fraction``). An opposite signal closes the position reduce-only and opens only
    in ``on_position_closed`` after the account is proven flat with no pending orders.
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, flat-checked deferred
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualBollingerQuantOptionsConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.bb1 = _PineBollinger(config.bb1_length, config.bb1_stddev)
        self.bb2 = _PineBollinger(config.bb2_length, config.bb2_stddev)
        self.rsi = _PineRsi(config.rsi_length)
        self._pending_reversal: tuple[OrderSide, float] | None = None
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
            self._update_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        side = self._update_indicators(bar.close.as_double())
        # A deferred reversal belongs to the bar that produced it only.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if side is None or self._has_pending():
            return

        close = bar.close.as_double()
        if (is_long and side == OrderSide.SELL) or (is_short and side == OrderSide.BUY):
            self._pending_reversal = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and not is_short:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        """Submit an opposite entry only after the account is flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._pending_reversal is None:
            return
        side, price = self._pending_reversal
        self._pending_reversal = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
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
        self._pending_reversal = None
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

    def _update_indicators(self, close: float) -> OrderSide | None:
        """Update all source indicators and return the current close signal."""
        self.bb1.update(close)
        self.bb2.update(close)
        self.rsi.update(close)
        return self._signal_side(
            close=close,
            lower=self.bb2.lower,
            upper=self.bb2.upper,
            rsi=self.rsi.value,
            buy_rsi_threshold=self.config.buy_rsi_threshold,
            sell_rsi_threshold=self.config.sell_rsi_threshold,
        )

    @staticmethod
    def _signal_side(
        *,
        close: float,
        lower: float | None,
        upper: float | None,
        rsi: float | None,
        buy_rsi_threshold: float,
        sell_rsi_threshold: float,
    ) -> OrderSide | None:
        """Return the FMZ direction only when both required indicators are ready."""
        if lower is None or upper is None or rsi is None:
            return None
        if close < lower and rsi <= buy_rsi_threshold:
            return OrderSide.BUY
        if close > upper and rsi >= sell_rsi_threshold:
            return OrderSide.SELL
        return None

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bb1.reset()
        self.bb2.reset()
        self.rsi.reset()
        self._pending_reversal = None
        self._exit_pending = False
