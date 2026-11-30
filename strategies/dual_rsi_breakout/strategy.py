from __future__ import annotations

from collections import deque
from datetime import timedelta
from decimal import Decimal

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-rsi-breakout"
# Source pyramiding=2: at most one fast and one slow logical leg at a time.
MAX_ENTRIES = 2


def evaluate_signals(
    *,
    fast_rsi: float,
    slow_rsi: float,
    close: float,
    sma: float,
    oversold: float,
    fast_exit_level: float,
    slow_exit_level: float,
) -> tuple[bool, bool, bool, bool]:
    """Return fast entry, slow entry, fast exit, and slow exit flags."""
    above_sma = close > sma
    return (
        fast_rsi < oversold and above_sma,
        slow_rsi < oversold and above_sma,
        fast_rsi > fast_exit_level,
        slow_rsi > slow_exit_level,
    )


def stop_hit(average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill, compared scaled by 100."""
    if average_entry <= 0.0:
        return True
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


class DualRsiBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rsi_length: PositiveInt = 16
    slow_rsi_length: PositiveInt = 31
    oversold: PositiveFloat = 91.0
    fast_exit_level: PositiveFloat = 70.0
    slow_exit_level: PositiveFloat = 68.0
    sma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.71


class DualRsiBreakout(Strategy):
    """Long-only dual-RSI strategy with two logical entry legs.

    The source uses 15-minute OHLC4 RSI values, a 200-bar close SMA filter,
    two-entry pyramiding, independent RSI exits, and a stop at 90 percent of
    the combined position average price.

    Managed runtime (Strategy Refactor V3): each leg is one exposure-increasing
    market order sized by the shared capital-fraction decision against the
    Runtime exposure snapshot. At most ``MAX_ENTRIES`` legs are open, and a leg
    submitted earlier on the same bar is added to the reserved exposure of the
    next leg. The static invariant ``order_fraction * MAX_ENTRIES <=
    max_total_exposure_fraction <= 1`` is validated at construction. The stop
    uses the actual average fill, latches, cancels open orders and keeps
    closing reduce-only until flat with nothing pending; no entry on that path.

    Changelog 2026-09-25: V3 managed per-leg sizing, same-bar leg reservation,
    stop latch.
    """

    def __init__(self, config: DualRsiBreakoutConfig) -> None:
        super().__init__(config)
        for name, value in (
            ("oversold", config.oversold),
            ("fast_exit_level", config.fast_exit_level),
            ("slow_exit_level", config.slow_exit_level),
        ):
            if value > 100.0:
                raise ValueError(f"{name} must be <= 100")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_ENTRIES > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * MAX_ENTRIES exceeds exposure envelope")

        self.instrument: Instrument | None = None
        self._fast_rsi = RelativeStrengthIndex(
            int(config.fast_rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._slow_rsi = RelativeStrengthIndex(
            int(config.slow_rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._closes: deque[float] = deque(maxlen=int(config.sma_length))
        self._close_sum = 0.0
        self._fast_entries: list[Quantity] = []
        self._slow_entries: list[Quantity] = []
        self._exit_pending = False
        self._last_sizing_reserved = 0.0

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
        values = self._advance(bar)
        in_position = not self._is_flat()
        if self._exit_pending or (in_position and self._stop_triggered(bar.low.as_double())):
            if self._latch_exit(in_position):
                return
        if values is None:
            return

        fast_rsi, slow_rsi, sma = values
        close = bar.close.as_double()

        fast_buy, slow_buy, fast_exit, slow_exit = evaluate_signals(
            fast_rsi=fast_rsi,
            slow_rsi=slow_rsi,
            close=close,
            sma=sma,
            oversold=float(self.config.oversold),
            fast_exit_level=float(self.config.fast_exit_level),
            slow_exit_level=float(self.config.slow_exit_level),
        )

        # Pine executes the fast entry before the slow entry and caps total
        # pyramiding at two entries, so preserve that deterministic ordering.
        # A leg submitted earlier on this bar stays reserved for the next leg.
        reserved_floor = None
        if fast_buy:
            reserved_floor = self._add_entry(self._fast_entries, close, reserved_floor)
        if slow_buy:
            self._add_entry(self._slow_entries, close, reserved_floor)
        if fast_exit:
            self._close_leg(self._fast_entries)
        if slow_exit:
            self._close_leg(self._slow_entries)

    def _advance(self, bar: Bar) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + close
        ) / 4.0
        self._fast_rsi.update_raw(ohlc4)
        self._slow_rsi.update_raw(ohlc4)

        if len(self._closes) == self._closes.maxlen:
            self._close_sum -= self._closes[0]
        self._closes.append(close)
        self._close_sum += close

        if (
            not self._fast_rsi.initialized
            or not self._slow_rsi.initialized
            or len(self._closes) < self._closes.maxlen
        ):
            return None
        sma = self._close_sum / len(self._closes)
        return float(self._fast_rsi.value), float(self._slow_rsi.value), sma

    def _entry_count(self) -> int:
        return len(self._fast_entries) + len(self._slow_entries)

    def _add_entry(
        self, leg: list[Quantity], price: float, reserved_floor: float | None,
    ) -> float | None:
        """Submit one sized leg; return the reserved floor for a later same-bar leg."""
        if self._entry_count() >= MAX_ENTRIES:
            return reserved_floor
        quantity = self._entry_quantity(price, reserved_floor=reserved_floor)
        if quantity is None:
            return reserved_floor
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)
        leg.append(quantity)
        return self._last_sizing_reserved + float(quantity) * price * float(self.instrument.multiplier)

    def _close_leg(self, leg: list[Quantity]) -> None:
        if not leg:
            return
        raw_quantity = sum((quantity.as_decimal() for quantity in leg), Decimal(0))
        quantity = self.instrument.make_qty(raw_quantity) if self.instrument else None
        if quantity is not None:
            order = self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
                reduce_only=True,
            )
            self.submit_order(order)
        leg.clear()

    def _entry_quantity(self, price: float, *, reserved_floor: float | None = None):
        """Use the Runtime snapshot; never assume flat equity or zero reservations.

        ``reserved_floor`` is the reserved exposure seen by an earlier leg on the
        same bar plus that leg's notional, so a leg the snapshot may not show yet
        is still reserved (never counted twice when the snapshot already has it).
        """
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            reserved = float(snapshot.reserved_open_order_exposure)
            if reserved_floor is not None:
                reserved = max(reserved, float(reserved_floor))
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
        self._last_sizing_reserved = reserved
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": reserved,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _stop_triggered(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        total_quantity = sum(float(position.quantity) for position in positions)
        if total_quantity <= 0.0:
            return True
        weighted_average = sum(
            float(position.avg_px_open) * float(position.quantity)
            for position in positions
        ) / total_quantity
        return stop_hit(weighted_average, low, float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._fast_entries.clear()
        self._slow_entries.clear()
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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._last_sizing_reserved = 0.0
        self._fast_rsi.reset()
        self._slow_rsi.reset()
        self._closes.clear()
        self._close_sum = 0.0
        self._fast_entries.clear()
        self._slow_entries.clear()
