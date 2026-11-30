from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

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


STRATEGY_SLUG = "tema-dema-hma-trend-following"


def weighted_moving_average(values: list[float], length: int) -> float | None:
    """Return a Pine-compatible WMA after a complete window is available."""
    if length < 1:
        raise ValueError("WMA length must be positive")
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(window, start=1)) / denominator


class ExponentialMovingAverage:
    """Track the recursive EMA used by the source strategy."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class TemaDemaHmaSignal:
    """Convert completed closes into the source's filtered crossover signals."""

    def __init__(
        self,
        *,
        tema_length: int,
        dema_length: int,
        hma_length: int,
        hma_trend_length: int,
    ) -> None:
        if min(tema_length, dema_length, hma_length, hma_trend_length) < 1:
            raise ValueError("All indicator lengths must be positive")
        self.tema_ema1 = ExponentialMovingAverage(tema_length)
        self.tema_ema2 = ExponentialMovingAverage(tema_length)
        self.tema_ema3 = ExponentialMovingAverage(tema_length)
        self.dema_ema1 = ExponentialMovingAverage(dema_length)
        self.dema_ema2 = ExponentialMovingAverage(dema_length)
        self.hma_length = hma_length
        self.hma_half_length = max(1, hma_length // 2)
        self.hma_root_length = max(1, round(math.sqrt(hma_length)))
        self.hma_trend_length = hma_trend_length
        capacity = hma_length + self.hma_root_length + hma_trend_length + 2
        self.closes: deque[float] = deque(maxlen=capacity)
        self.hma_components: deque[float] = deque(maxlen=self.hma_root_length)
        self.hma_values: deque[float] = deque(maxlen=hma_trend_length + 1)
        self.previous_tema: float | None = None
        self.previous_dema: float | None = None

    def update(self, close: float) -> str | None:
        """Return LONG, SHORT, or None for one completed source bar."""
        tema_ema1 = self.tema_ema1.update(close)
        tema_ema2 = self.tema_ema2.update(tema_ema1)
        tema_ema3 = self.tema_ema3.update(tema_ema2)
        tema = 3.0 * (tema_ema1 - tema_ema2) + tema_ema3

        dema_ema1 = self.dema_ema1.update(close)
        dema_ema2 = self.dema_ema2.update(dema_ema1)
        dema = 2.0 * dema_ema1 - dema_ema2

        self.closes.append(close)
        half = weighted_moving_average(list(self.closes), self.hma_half_length)
        full = weighted_moving_average(list(self.closes), self.hma_length)
        if half is not None and full is not None:
            self.hma_components.append(2.0 * half - full)
        hma = weighted_moving_average(list(self.hma_components), self.hma_root_length)
        if hma is not None:
            self.hma_values.append(hma)

        crossed_up = (
            self.previous_tema is not None
            and self.previous_dema is not None
            and self.previous_tema <= self.previous_dema
            and tema > dema
        )
        crossed_down = (
            self.previous_tema is not None
            and self.previous_dema is not None
            and self.previous_tema >= self.previous_dema
            and tema < dema
        )
        self.previous_tema = tema
        self.previous_dema = dema

        if len(self.hma_values) < self.hma_trend_length + 1:
            return None
        current_hma = self.hma_values[-1]
        prior_hma_values = list(self.hma_values)[:-1]
        rising = all(current_hma > value for value in prior_hma_values)
        falling = all(current_hma < value for value in prior_hma_values)
        if crossed_up and rising:
            return "LONG"
        if crossed_down and falling:
            return "SHORT"
        return None


class TemaDemaHmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 427449 execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    tema_length: PositiveInt = 8
    dema_length: PositiveInt = 43
    hma_length: PositiveInt = 52
    hma_trend_length: PositiveInt = 2
    warmup_days: PositiveInt = 4
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0767095


class TemaDemaHmaTrendFollowing(Strategy):
    """Reverse a net position on TEMA and DEMA crosses confirmed by HMA trend.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot; the source fixed 1 BTC
    order maps to order_fraction 0.0639246 of initial_capital 100000 at the original
    venue leverage 10 (median BTC daily close 63924.6, 2026-05-22..2026-08-20). The
    source's doubled reversal order is replaced by a reduce-only close followed, once
    flat with nothing pending, by a normal-size entry from ``on_position_closed``. V3
    adds a ``stop_loss_pct`` loss exit (not in the source) from the actual average entry
    (``avg_px_open``) on completed bars; it cancels open orders and latches reduce-only
    closes until flat with nothing pending. A position without a strategy record is
    closed.
    """

    def __init__(self, config: TemaDemaHmaTrendFollowingConfig) -> None:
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
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal = self._new_signal()

    def _new_signal(self) -> TemaDemaHmaSignal:
        """Return fresh indicator state for startup and engine resets."""
        return TemaDemaHmaSignal(
            tema_length=self.config.tema_length,
            dema_length=self.config.dema_length,
            hma_length=self.config.hma_length,
            hma_trend_length=self.config.hma_trend_length,
        )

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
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
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        """Update the signal; return ``(long_signal, short_signal)`` on tradable bars."""
        side = self.signal.update(bar.close.as_double())
        if not trade:
            return None
        return side == "LONG", side == "SHORT"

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
        self.signal = self._new_signal()
        self._exit_pending = False
        self._deferred_entry = None
