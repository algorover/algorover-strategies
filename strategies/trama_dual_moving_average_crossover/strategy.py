from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trama-dual-moving-average-crossover"


class TramaDualSignal:
    """Return ordered SMA and TRAMA entry commands from completed bars."""

    def __init__(self, *, fast_period: int, slow_period: int, trama_length: float) -> None:
        if fast_period < 1 or slow_period < 1:
            raise ValueError("moving average periods must be positive")
        if fast_period >= slow_period:
            raise ValueError("fast_period must be less than slow_period")
        if trama_length <= 0.0:
            raise ValueError("trama_length must be positive")
        self.fast_period = fast_period
        self.slow_period = slow_period
        self.filter = 2.0 / (trama_length + 1.0)
        self.closes: deque[float] = deque(maxlen=slow_period)
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.previous_close: float | None = None
        self.previous_trama: float | None = None

    def update(self, close: float) -> list[tuple[str, str]]:
        """Return direction and source pairs in the FMZ statement order."""
        commands: list[tuple[str, str]] = []
        self.closes.append(close)
        fast = self._average(self.fast_period)
        slow = self._average(self.slow_period)
        if fast is not None and slow is not None:
            if (
                self.previous_fast is not None
                and self.previous_slow is not None
                and fast > slow
                and self.previous_fast <= self.previous_slow
            ):
                commands.append(("LONG", "SMA"))
            elif (
                self.previous_fast is not None
                and self.previous_slow is not None
                and fast < slow
                and self.previous_fast >= self.previous_slow
            ):
                commands.append(("SHORT", "SMA"))
            self.previous_fast = fast
            self.previous_slow = slow

        trama = close if self.previous_trama is None else (
            (close - self.previous_trama) * self.filter + self.previous_trama
        )
        if self.previous_close is not None and self.previous_trama is not None:
            if close > trama and self.previous_close <= self.previous_trama:
                commands.append(("LONG", "TRAMA"))
            elif close < trama and self.previous_close >= self.previous_trama:
                commands.append(("SHORT", "TRAMA"))
        self.previous_close = close
        self.previous_trama = trama
        return commands

    def _average(self, period: int) -> float | None:
        if len(self.closes) < period:
            return None
        values = list(self.closes)[-period:]
        return sum(values) / period


def protected_exit_reason(
    *,
    is_long: bool,
    entry_price: float,
    high: float,
    low: float,
    take_profit_pct: float,
    stop_loss_pct: float,
) -> str | None:
    """Return STOP or TAKE_PROFIT, with a deterministic stop-first tie break."""
    take_fraction = take_profit_pct / 100.0
    stop_fraction = stop_loss_pct / 100.0
    if is_long:
        stop_hit = low <= entry_price * (1.0 - stop_fraction)
        target_hit = high >= entry_price * (1.0 + take_fraction)
    else:
        stop_hit = high >= entry_price * (1.0 + stop_fraction)
        target_hit = low <= entry_price * (1.0 - take_fraction)
    if stop_hit:
        return "STOP"
    if target_hit:
        return "TAKE_PROFIT"
    return None


class TramaDualMovingAverageCrossoverConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 473362 daily crossover execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-DAY-LAST-INTERNAL"
    fast_period: PositiveInt = 4
    slow_period: PositiveInt = 28
    trama_length: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    fallback_stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 35
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.063939
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077


class TramaDualMovingAverageCrossover(Strategy):
    """Trade FMZ 473362 SMA and TRAMA crossings with TRAMA-only brackets.

    Managed runtime (Strategy Refactor V3): every opening order is sized by
    ``capital_fraction_decision`` against the Runtime exposure snapshot (legacy fixed
    1 BTC mapped to ``order_fraction``). A reversal closes the open position
    reduce-only first and opens the new side only in ``on_position_closed`` once the
    account is flat with no pending orders. TRAMA-origin positions keep the source
    percent take-profit/stop; SMA-origin positions (no source stop) and positions of
    unknown origin after a restart use ``fallback_stop_loss_pct`` from the actual
    average fill. Every exit cancels orders and closes reduce-only through a
    persistent latch until flat with nothing pending; a position without a usable
    average price is latch-closed.
    """

    def __init__(self, config: TramaDualMovingAverageCrossoverConfig) -> None:
        super().__init__(config)
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("stop_loss_pct", "fallback_stop_loss_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100:
                raise ValueError(f"{name} must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = TramaDualSignal(
            fast_period=config.fast_period,
            slow_period=config.slow_period,
            trama_length=config.trama_length,
        )
        self.pending_entry_origin: str | None = None
        self.active_entry_origin: str | None = None
        self.entry_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[str, str, float] | None = None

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
            self.signal.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        commands = self.signal.update(bar.close.as_double())
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending:
            self._latch_exit(not self.portfolio.is_flat(self.config.instrument_id))
            if self._exit_pending:
                return
        if not self._has_pending_orders():
            for direction, origin in commands:
                if self._enter_if_actionable(direction, origin, bar.close.as_double()):
                    return
            self._exit_protected_position(bar)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _enter_if_actionable(self, direction: str, origin: str, price: float) -> bool:
        """Act on the first command not suppressed by Pine's no-pyramiding default."""
        assert self.instrument is not None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (direction == "LONG" and is_long) or (direction == "SHORT" and is_short):
            return False
        if is_long or is_short:
            # Close the opposite side first; open only once actually flat.
            self._deferred_entry = (direction, origin, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return self._submit_entry(direction, origin, price)

    def _submit_entry(self, direction: str, origin: str, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.pending_entry_origin = origin
        self.submit_order(order)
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

    def on_position_opened(self, event) -> None:
        """Capture the fill price used by Pine's position-average exit levels."""
        if event.instrument_id != self.config.instrument_id:
            return
        self.active_entry_origin = self.pending_entry_origin
        self.pending_entry_origin = None
        self.entry_price = float(event.avg_px_open)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self.active_entry_origin = None
        self.entry_price = None
        deferred, self._deferred_entry = self._deferred_entry, None
        if deferred is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending_orders():
            return
        self._submit_entry(*deferred)

    def _average_entry(self) -> float | None:
        if self.entry_price is not None and self.entry_price > 0.0:
            return self.entry_price
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else 0.0
        return avg if avg > 0.0 else None

    def _exit_protected_position(self, bar: Bar) -> None:
        """TRAMA brackets (stop first) or the fallback stop for other positions."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not is_long and not is_short:
            return
        entry = self._average_entry()
        if entry is None:
            self._latch_exit(True)  # unknown entry price: fail closed
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self.active_entry_origin == "TRAMA":
            reason = protected_exit_reason(
                is_long=is_long,
                entry_price=entry,
                high=high,
                low=low,
                take_profit_pct=self.config.take_profit_pct,
                stop_loss_pct=self.config.stop_loss_pct,
            )
        else:
            pct = float(self.config.fallback_stop_loss_pct)
            hit = (low * 100.0 <= entry * (100.0 - pct)) if is_long else (
                high * 100.0 >= entry * (100.0 + pct))
            reason = "STOP" if hit else None
        if reason is not None:
            self._latch_exit(True)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.pending_entry_origin = None
        self.active_entry_origin = None
        self.entry_price = None
