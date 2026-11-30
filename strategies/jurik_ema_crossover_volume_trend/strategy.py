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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "jurik-ema-crossover-volume-trend"


@dataclass(frozen=True)
class CrossoverSignal:
    """Return completed-bar averages and entry direction."""

    ema: float
    jurik: float
    enter_long: bool
    enter_short: bool


class JurikEmaSignalCalculator:
    """Reproduce the source finite alpha-weighted average and EMA crosses."""

    def __init__(self, jurik_period: int, ema_period: int, volume_threshold: float) -> None:
        self.closes: deque[float] = deque(maxlen=jurik_period)
        self.ema = ExponentialMovingAverage(ema_period)
        self.volume_threshold = volume_threshold
        self.previous_close: float | None = None
        self.previous_ema: float | None = None
        self.previous_jurik: float | None = None

    def update(self, close_price: float, volume: float) -> CrossoverSignal | None:
        """Update one completed bar and return None until the Jurik window is full."""
        self.closes.append(close_price)
        self.ema.update_raw(close_price)
        ema_value = self.ema.value
        if len(self.closes) < self.closes.maxlen:
            self.previous_close = close_price
            self.previous_ema = ema_value
            return None

        # Pine source[i] assigns weight 0.5^(i + 1) from newest to oldest.
        newest_first = reversed(self.closes)
        weights = [0.5 ** (index + 1) for index in range(len(self.closes))]
        jurik_value = sum(price * weight for price, weight in zip(newest_first, weights)) / sum(weights)

        close_crossed_above = (
            self.previous_close is not None
            and self.previous_ema is not None
            and close_price > ema_value
            and self.previous_close <= self.previous_ema
        )
        close_crossed_below = (
            self.previous_close is not None
            and self.previous_ema is not None
            and close_price < ema_value
            and self.previous_close >= self.previous_ema
        )
        jurik_crossed_above = (
            self.previous_jurik is not None
            and self.previous_ema is not None
            and jurik_value > ema_value
            and self.previous_jurik <= self.previous_ema
        )
        jurik_crossed_below = (
            self.previous_jurik is not None
            and self.previous_ema is not None
            and jurik_value < ema_value
            and self.previous_jurik >= self.previous_ema
        )
        volume_confirmed = volume > self.volume_threshold
        signal = CrossoverSignal(
            ema=ema_value,
            jurik=jurik_value,
            enter_long=(
                close_crossed_above
                and jurik_crossed_above
                and close_price > ema_value
                and jurik_value < close_price
                and volume_confirmed
            ),
            enter_short=(
                close_crossed_below
                and jurik_crossed_below
                and close_price < ema_value
                and jurik_value > close_price
                and volume_confirmed
            ),
        )
        self.previous_close = close_price
        self.previous_ema = ema_value
        self.previous_jurik = jurik_value
        return signal

    def reset(self) -> None:
        """Clear all completed-bar and indicator state."""
        self.closes.clear()
        self.ema.reset()
        self.previous_close = None
        self.previous_ema = None
        self.previous_jurik = None


class JurikEmaCrossoverVolumeTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration matching the numeric inputs of FMZ strategy 445457."""

    instrument_id: InstrumentId
    bar_type: BarType
    jurik_period: PositiveInt = 50
    ema_period: PositiveInt = 200
    volume_threshold: float = 10000.0
    risk_factor: float = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0085


class JurikEmaCrossoverVolumeTrendStrategy(Strategy):
    """Trade both directions on simultaneous price and weighted-average EMA crosses.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy fixed one-unit target is
    mapped to ``order_fraction``); one netting position. An opposite signal closes
    the open position reduce-only first and defers the new side until
    ``on_position_closed`` proves the account flat with no pending orders, instead of
    one two-unit netting order. The added ``stop_loss_pct`` loss exit (not in the
    source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending; no entry on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: JurikEmaCrossoverVolumeTrendStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        if config.volume_threshold < 0:
            raise ValueError("The volume threshold cannot be negative")
        if config.risk_factor < 0:
            raise ValueError("The risk factor cannot be negative")

        self.instrument: Instrument | None = None
        self.calculator = JurikEmaSignalCalculator(
            config.jurik_period,
            config.ema_period,
            config.volume_threshold,
        )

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
            self.calculator.update(data.close.as_double(), data.volume.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self.calculator.update(bar.close.as_double(), bar.volume.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending_orders():
            return

        if signal.enter_long and not is_long:
            side = OrderSide.BUY
        elif signal.enter_short and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._submit_entry(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._submit_entry(side, price)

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
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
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

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, order_side: OrderSide, price: float) -> None:
        """Submit one managed opening; reversals are closed first by the caller."""
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=order_side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.calculator.reset()
