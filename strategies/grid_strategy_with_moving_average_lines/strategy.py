from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from math import floor, sqrt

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

STRATEGY_SLUG = "grid-strategy-with-moving-average-lines"


def _sma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _wma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    denominator = length * (length + 1) / 2
    return sum(value * weight for weight, value in enumerate(window, 1)) / denominator


def _linear_regression(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2
    y_mean = sum(window) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = sum(
        (index - x_mean) * (value - y_mean) for index, value in enumerate(window)
    ) / denominator
    return y_mean + slope * (length - 1 - x_mean)


def _ema_next(previous: float | None, values: list[float], length: int) -> float | None:
    if previous is None:
        return _sma(values, length)
    alpha = 2.0 / (length + 1)
    return alpha * values[-1] + (1.0 - alpha) * previous


def _rma_next(previous: float | None, values: list[float], length: int) -> float | None:
    if previous is None:
        return _sma(values, length)
    return (previous * (length - 1) + values[-1]) / length


def _hma(values: list[float], length: int) -> float | None:
    half = max(1, floor(length / 2))
    root = max(1, floor(sqrt(length) + 0.5))
    if len(values) < length + root - 1:
        return None
    differences: list[float] = []
    for end in range(len(values) - root + 1, len(values) + 1):
        prefix = values[:end]
        half_wma = _wma(prefix, half)
        full_wma = _wma(prefix, length)
        assert half_wma is not None and full_wma is not None
        differences.append(2.0 * half_wma - full_wma)
    return _wma(differences, root)


@dataclass(frozen=True)
class GridSignals:
    """Signal indexes entered and exited on the current completed bar."""

    entries: tuple[int, ...]
    exits: tuple[int, ...]


class GridSignalEngine:
    """Pure bar-close signal engine mirroring the fifteen Pine grid legs."""

    def __init__(
        self,
        ma_length: int,
        ma_type: str,
        grid_logic: str,
        band_multiplier: float,
    ) -> None:
        self.ma_length = ma_length
        self.ma_type = ma_type
        self.grid_logic = grid_logic
        self.band_multiplier = band_multiplier
        self.ohlc4_values: list[float] = []
        self.true_ranges: list[float] = []
        self.zone_inputs: list[list[float]] = [[] for _ in range(16)]
        self.zone_emas: list[float | None] = [None] * 16
        self.active: list[bool] = [False] * 15
        self.previous_close: float | None = None
        self.previous_low: float | None = None
        self.previous_high: float | None = None
        self.previous_entries: list[float] | None = None
        self.previous_exits: list[float] | None = None
        self.ma_ema: float | None = None
        self.ma_rma: float | None = None
        self.atr_rma: float | None = None

    def update(
        self,
        high: float,
        low: float,
        close: float,
        open_price: float,
        evaluate: bool = True,
    ) -> GridSignals:
        ohlc4 = (open_price + high + low + close) / 4.0
        self.ohlc4_values.append(ohlc4)
        main = self._moving_average()

        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        self.true_ranges.append(true_range)
        self.atr_rma = _rma_next(self.atr_rma, self.true_ranges, self.ma_length)

        entries: tuple[int, ...] = ()
        exits: tuple[int, ...] = ()
        if main is not None and self.atr_rma is not None:
            entry_levels, exit_levels = self._levels(main, self.atr_rma)
            if entry_levels is not None and exit_levels is not None:
                entered: list[int] = []
                exited: list[int] = []
                if (
                    evaluate
                    and self.previous_entries is not None
                    and self.previous_exits is not None
                ):
                    assert self.previous_low is not None and self.previous_high is not None
                    for index, level in enumerate(entry_levels):
                        crossed = low < level and self.previous_low >= self.previous_entries[index]
                        if crossed and not self.active[index]:
                            self.active[index] = True
                            entered.append(index)
                    for index, level in enumerate(exit_levels):
                        crossed = high > level and self.previous_high <= self.previous_exits[index]
                        if crossed and self.active[index]:
                            self.active[index] = False
                            exited.append(index)
                entries = tuple(entered)
                exits = tuple(exited)
                self.previous_entries = entry_levels
                self.previous_exits = exit_levels

        self.previous_close = close
        self.previous_low = low
        self.previous_high = high
        return GridSignals(entries=entries, exits=exits)

    def _moving_average(self) -> float | None:
        if self.ma_type == "EMA":
            self.ma_ema = _ema_next(self.ma_ema, self.ohlc4_values, self.ma_length)
            return self.ma_ema
        if self.ma_type == "RMA":
            self.ma_rma = _rma_next(self.ma_rma, self.ohlc4_values, self.ma_length)
            return self.ma_rma
        if self.ma_type == "SMA":
            return _sma(self.ohlc4_values, self.ma_length)
        if self.ma_type == "WMA":
            return _wma(self.ohlc4_values, self.ma_length)
        if self.ma_type == "HMA":
            return _hma(self.ohlc4_values, self.ma_length)
        return _linear_regression(self.ohlc4_values, self.ma_length)

    def _levels(
        self,
        main: float,
        atr: float,
    ) -> tuple[list[float], list[float]] | tuple[None, None]:
        raw_levels: list[float] = []
        for direction in (-1.0, 1.0):
            for multiple in range(1, 9):
                if self.grid_logic == "ATR":
                    raw = main + direction * atr * self.band_multiplier * multiple
                else:
                    raw = main * (
                        1.0 + direction * self.band_multiplier * 0.01 * multiple
                    )
                raw_levels.append(raw)

        for index, raw in enumerate(raw_levels):
            self.zone_inputs[index].append(raw)
            self.zone_emas[index] = _ema_next(
                self.zone_emas[index], self.zone_inputs[index], 5
            )
        if any(value is None for value in self.zone_emas):
            return None, None

        zones = [float(value) for value in self.zone_emas if value is not None]
        discounts = zones[:8]
        premiums = zones[8:]
        entry_levels = list(reversed(discounts[:7])) + [main] + premiums[:7]
        exit_levels = list(reversed(discounts[:6])) + [main] + premiums
        return entry_levels, exit_levels


class GridStrategyWithMovingAverageLinesConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 100
    ma_type: str = "SMA"
    grid_logic: str = "ATR"
    band_multiplier: PositiveFloat = 2.5
    atr_length: PositiveInt = 100
    max_open_legs: PositiveInt = 10
    warmup_days: PositiveInt = 110
    stop_loss_pct: PositiveFloat = 20.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class GridStrategyWithMovingAverageLines(Strategy):
    """Long-only moving-average grid ported from FMZ strategy 435954.

    Signals use completed daily OHLC4 bars, a configurable moving average,
    Wilder ATR with the source MA length, and five-period EMA-smoothed zones.
    The exposed ``atr_length`` preserves the Pine input, which the source does
    not use.

    Managed runtime contract (V3): each grid leg is one ``order_fraction`` of
    ``initial_capital x leverage`` (the source fixed ``cash_per_order`` 10000 on a
    100000 account maps to 0.1), sized once by the shared capital-fraction decision
    against the Runtime exposure snapshot. At most ``max_open_legs`` (source
    pyramiding 10) legs are open, so ``order_fraction x max_open_legs`` must fit the
    envelope. Legs entered on the same bar are excluded from the snapshot and added
    back at their submitted notional so each is counted exactly once. A leg exit
    sells that leg's submitted quantity reduce-only, capped by the actual position;
    the last active leg closes the whole position. An entry order that is denied or
    rejected releases its leg. A migration-added percent stop (``stop_loss_pct``)
    from the actual average fill, checked on completed bars, cancels orders, clears
    every leg and latches reduce-only closes until flat with no pending orders. The
    stop is derived from ``avg_px_open`` on every bar, so a position without leg
    state (e.g. after a restart) stays protected.
    """

    def __init__(self, config: GridStrategyWithMovingAverageLinesConfig) -> None:
        super().__init__(config)
        if config.ma_type not in ("EMA", "HMA", "LSMA", "RMA", "SMA", "WMA"):
            raise ValueError("ma_type must be EMA, HMA, LSMA, RMA, SMA, or WMA")
        if config.grid_logic not in ("ATR", "Percent"):
            raise ValueError("grid_logic must be ATR or Percent")
        if config.max_open_legs > 10:
            raise ValueError("max_open_legs cannot exceed the source pyramiding limit")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        # Static invariant: every allowed leg together must fit the envelope.
        legs_fraction = config.order_fraction * int(config.max_open_legs)
        if legs_fraction > config.max_total_exposure_fraction * (1.0 + 1e-9):
            raise ValueError("order_fraction x max_open_legs exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = GridSignalEngine(
            ma_length=int(config.ma_length),
            ma_type=config.ma_type,
            grid_logic=config.grid_logic,
            band_multiplier=float(config.band_multiplier),
        )
        self._leg_quantities: list[object | None] = [None] * 15
        self._leg_orders: dict[str, int] = {}
        self._exit_pending = False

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
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_signals(data, submit=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_signals(bar, submit=True)

    def _update_signals(self, bar: Bar, submit: bool) -> None:
        signals = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            open_price=bar.open.as_double(),
            evaluate=submit,
        )
        if not submit:
            return
        if (self._exit_pending or self._stop_breached(bar)) and self._latch_exit():
            return
        close = bar.close.as_double()
        open_legs = sum(quantity is not None for quantity in self._leg_quantities)
        prior_legs: list[tuple[str, float]] = []
        for index in signals.entries:
            if open_legs >= int(self.config.max_open_legs):
                self._signals.active[index] = False
                continue
            submitted = self._enter_leg(index, close, tuple(prior_legs))
            if submitted is None:
                self._signals.active[index] = False
                continue
            prior_legs.append(submitted)
            open_legs += 1

        for index in signals.exits:
            self._exit_leg(index)

    def _enter_leg(
        self,
        index: int,
        price: float,
        prior_legs: tuple[tuple[str, float], ...],
    ) -> tuple[str, float] | None:
        """Submit one sized leg; return its order id and submitted notional."""
        assert self.instrument is not None
        quantity = self._qty(price, prior_legs)
        if quantity is None:
            return None
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        order_id = str(order.client_order_id)
        self._leg_quantities[index] = quantity
        self._leg_orders[order_id] = index
        self.submit_order(order)
        if self._leg_quantities[index] is None:
            # Denied synchronously before reaching the venue.
            return None
        return order_id, float(quantity) * price * float(self.instrument.multiplier)

    def _exit_leg(self, index: int) -> None:
        """Sell this leg's submitted quantity reduce-only, capped by the actual position."""
        assert self.instrument is not None
        quantity = self._leg_quantities[index]
        if quantity is None:
            return
        entry_unfilled = index in self._leg_orders.values()
        self._release_leg(index)
        if entry_unfilled:
            # Entered earlier on this bar: its buy is queued ahead of this reduce-only sell.
            self._submit_reduce(float(quantity))
            return
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return
        if all(leg is None for leg in self._leg_quantities):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        self._submit_reduce(min(float(positions[0].quantity), float(quantity)))

    def _submit_reduce(self, reduce_qty: float) -> None:
        assert self.instrument is not None
        if reduce_qty <= 0.0:
            return
        try:
            qty = self.instrument.make_qty(reduce_qty, round_down=True)
        except ValueError:
            return
        if qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=qty,
                reduce_only=True,
            )
        )

    def _release_leg(self, index: int) -> None:
        self._leg_quantities[index] = None
        for order_id, leg in list(self._leg_orders.items()):
            if leg == index:
                del self._leg_orders[order_id]

    def _entry_not_executed(self, event) -> None:
        """A denied or rejected entry never filled: release its leg and grid flag."""
        index = self._leg_orders.pop(str(event.client_order_id), None)
        if index is None:
            return
        self._leg_quantities[index] = None
        self._signals.active[index] = False

    def on_order_denied(self, event) -> None:
        self._entry_not_executed(event)

    def on_order_rejected(self, event) -> None:
        self._entry_not_executed(event)

    def on_order_filled(self, event) -> None:
        self._leg_orders.pop(str(event.client_order_id), None)

    def _reset_legs(self) -> None:
        self._leg_quantities = [None] * 15
        self._leg_orders.clear()
        self._signals.active = [False] * 15

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        for position in positions:
            average = float(position.avg_px_open)
            if average > 0.0 and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
        return False

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._reset_legs()
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _qty(self, price: float, prior_legs: tuple[tuple[str, float], ...] = ()):
        """Size one leg from the Runtime snapshot plus this bar's earlier legs.

        Earlier same-bar legs are excluded from the snapshot and added back explicitly at
        their submitted notional so each leg is counted exactly once.
        """
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            excluded = {"exclude_order_ids": tuple(key for key, _ in prior_legs)} if prior_legs else {}
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
                **excluded,
            )
            reserved = snapshot.reserved_open_order_exposure + sum(n for _, n in prior_legs)
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals = GridSignalEngine(
            ma_length=int(self.config.ma_length),
            ma_type=self.config.ma_type,
            grid_logic=self.config.grid_logic,
            band_multiplier=float(self.config.band_multiplier),
        )
        self._leg_quantities = [None] * 15
        self._leg_orders = {}
        self._exit_pending = False
