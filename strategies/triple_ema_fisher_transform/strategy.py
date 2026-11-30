from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-fisher-transform"


class _Tema:
    """Calculate TEMA from three chained repository-supported EMA indicators."""

    def __init__(self, length: int) -> None:
        self._e1 = ExponentialMovingAverage(length)
        self._e2 = ExponentialMovingAverage(length)
        self._e3 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._e1.update_raw(price)
        if not self._e1.initialized:
            return None
        self._e2.update_raw(self._e1.value)
        if not self._e2.initialized:
            return None
        self._e3.update_raw(self._e2.value)
        if not self._e3.initialized:
            return None
        return 3.0 * self._e1.value - 3.0 * self._e2.value + self._e3.value

    def reset(self) -> None:
        self._e1.reset()
        self._e2.reset()
        self._e3.reset()


class _FisherTransform:
    """Apply the source midpoint normalization, recursion, and optional smoothing."""

    def __init__(self, length: int, smoothing: int) -> None:
        self._prices: deque[float] = deque(maxlen=length)
        self._values: deque[float] = deque(maxlen=smoothing)
        self._smoothing = smoothing
        self._previous: float | None = None

    def update(self, high: float, low: float) -> float | None:
        price = (high + low) / 2.0
        self._prices.append(price)
        price_range = max(self._prices) - min(self._prices)
        if price_range == 0.0:
            return None

        normalized = 0.5 * (2.0 * ((price - min(self._prices)) / price_range) - 1.0)
        clipped = min(max(normalized, -0.999), 0.999)
        recursive = 0.5 * log((1.0 + clipped) / (1.0 - clipped))
        recursive += 0.5 * (self._previous if self._previous is not None else 0.0)

        if self._smoothing == 1:
            value = recursive
        else:
            self._values.append(recursive)
            if len(self._values) < self._smoothing:
                return None
            value = sum(self._values) / self._smoothing
        self._previous = value
        return value

    def reset(self) -> None:
        self._prices.clear()
        self._values.clear()
        self._previous = None


def _crossed_above(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a <= previous_b and current_a > current_b


def _crossed_below(previous_a: float, previous_b: float, current_a: float, current_b: float) -> bool:
    return previous_a >= previous_b and current_a < current_b


def _signal_flags(
    previous_close: float,
    previous_tema: float,
    previous_fisher: float,
    close: float,
    tema: float,
    fisher: float,
) -> tuple[bool, bool, bool, bool]:
    """Return ``(enter_long, enter_short, exit_long, exit_short)`` for one bar."""
    price_up = _crossed_above(previous_close, previous_tema, close, tema)
    price_down = _crossed_below(previous_close, previous_tema, close, tema)
    fisher_up = _crossed_above(previous_fisher, 0.0, fisher, 0.0)
    fisher_down = _crossed_below(previous_fisher, 0.0, fisher, 0.0)
    return price_up and fisher_up, price_down and fisher_down, price_down or fisher_down, price_up or fisher_up


class TripleEmaFisherTransformConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tema_length: PositiveInt = 21
    fisher_length: PositiveInt = 10
    fisher_smoothing: PositiveInt = 1
    warmup_days: PositiveInt = 105
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TripleEmaFisherTransform(Strategy):
    """Trade simultaneous daily TEMA price crosses and Fisher zero-line crosses.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source account-
    balance ``notional_fraction`` 0.1 maps to ``leverage x order_fraction``). The source
    has no stop, so V3 adds a ``stop_loss_pct`` loss exit (not in the source): a
    completed bar low (long) / high (short) at the percentage from the actual average
    entry (``avg_px_open``) closes reduce-only and latches (cancel open orders, keep
    closing) until flat with nothing pending; a position without a strategy record is
    closed the same way. A reversal closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: TripleEmaFisherTransformConfig) -> None:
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
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._tema = _Tema(int(config.tema_length))
        self._fisher = _FisherTransform(int(config.fisher_length), int(config.fisher_smoothing))
        self._previous_close: float | None = None
        self._previous_tema: float | None = None
        self._previous_fisher: float | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        flags = self._advance(bar)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if flags is None or self._has_pending():
            return
        enter_long, enter_short, exit_long, exit_short = flags
        close = bar.close.as_double()
        if enter_long:
            if not is_long:
                self._stage(OrderSide.BUY, close)
        elif enter_short:
            if not is_short:
                self._stage(OrderSide.SELL, close)
        elif (exit_long and is_long) or (exit_short and is_short):
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool] | None:
        """Update indicators; return the source flags once both crosses are defined."""
        previous_close = self._previous_close
        previous_tema = self._previous_tema
        previous_fisher = self._previous_fisher
        close, tema, fisher, ready = self._update(bar)
        if not ready or previous_close is None or previous_tema is None or previous_fisher is None:
            return None
        return _signal_flags(
            previous_close,
            previous_tema,
            previous_fisher,
            close,
            tema,
            fisher,
        )

    def _update(self, bar: Bar) -> tuple[float, float, float, bool]:
        """Update indicators and return ``(close, tema, fisher, ready)``."""
        close = bar.close.as_double()
        tema_value = self._tema.update(close)
        fisher_value = self._fisher.update(bar.high.as_double(), bar.low.as_double())
        if tema_value is None or fisher_value is None:
            # A missing source value breaks crossover continuity for the next bar.
            self._previous_close = None
            self._previous_tema = None
            self._previous_fisher = None
            return close, 0.0, 0.0, False
        tema = float(tema_value)
        fisher = float(fisher_value)
        self._previous_close = close
        self._previous_tema = tema
        self._previous_fisher = fisher
        return close, tema, fisher, True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _quantity(self, price: float):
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

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tema.reset()
        self._fisher.reset()
        self._previous_close = None
        self._previous_tema = None
        self._previous_fisher = None
        self._exit_pending = False
        self._deferred_entry = None
