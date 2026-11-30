from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sqm-linreg-zero-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pine_linreg(values: list[float], offset: int = 0) -> float:
    n = len(values)
    if n == 0:
        return 0.0
    if n == 1:
        return values[0]
    sum_x = sum(range(n))
    sum_y = sum(values)
    sum_xy = sum(i * y for i, y in enumerate(values))
    sum_x2 = sum(i * i for i in range(n))
    denom = n * sum_x2 - sum_x * sum_x
    slope = 0.0 if denom == 0.0 else (n * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / n
    return intercept + slope * ((n - 1) - offset)


class SqmLinregZeroBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    strategy_logic: str = "Cross above 0"
    enable_long: bool = True
    enable_short: bool = True
    long_stop_pct: PositiveFloat = 5.0
    long_take_pct: PositiveFloat = 5.0
    short_stop_pct: PositiveFloat = 5.0
    short_take_pct: PositiveFloat = 5.0
    kc_length: PositiveInt = 20
    signal_length: PositiveInt = 5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SqmLinregZeroBracketFlip(Strategy):
    """LazyBear SQM linreg-zero sticky (default) or val/signal cross with percent brackets.

    FMZ index 4600 (Lazy-Bear-Squeeze-Momentum-Strategy.md). Default Pine
    ``strategy_logic = Cross above 0`` is a sticky stance: long while linreg val
    >= 0, short while val < 0. ``LazyBear`` uses ``crossover/crossunder`` of val
    vs SMA(val, 5). Val is ``ta.linreg(close - avg(avg(highest, lowest), sma), kc, 0)``.
    BB/KC squeeze flags are plot-only and omitted. Pine same-side ``strategy.close``
    on the entry bar is omitted so the 5% SL/TP can hold; opposite-signal flips
    still reverse. Brackets freeze at 5% of entry (Pine plot uses
    ``position_avg_price``). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): opening orders go only through the shared
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes the open position
    reduce-only first and opens the new side (arming its brackets) only after
    ``on_position_closed`` proves the account flat with no pending orders. A bracket
    touch cancels open orders and latches reduce-only closes until flat with nothing
    pending. After a restart the brackets are rebuilt from the actual average entry
    (``avg_px_open``); a net position without a strategy position record is closed.
    """

    def __init__(self, config: SqmLinregZeroBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("long_stop_pct", "short_stop_pct"):
            if not 0.1 <= float(getattr(config, name)) < 100.0:
                raise ValueError(f"{name} must be at least 0.1 and below 100")
        if config.short_take_pct >= 100.0:
            raise ValueError("short_take_pct must be below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        logic = str(config.strategy_logic)
        if logic not in ("Cross above 0", "LazyBear"):
            raise ValueError("strategy_logic must be 'Cross above 0' or 'LazyBear'")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        kc = int(config.kc_length)
        self._highs: deque[float] = deque(maxlen=kc)
        self._lows: deque[float] = deque(maxlen=kc)
        self._closes: deque[float] = deque(maxlen=kc)
        self._linreg_inputs: deque[float] = deque(maxlen=kc)
        self._signal_window: deque[float] = deque(maxlen=int(config.signal_length))
        self._val: float | None = None
        self._signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        long_sqm, short_sqm = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short

        unrecorded = in_position and self._stop_price <= 0.0 and not self._rebuild_bracket(is_long)
        hit = in_position and not unrecorded and self._bracket_hit(is_long, high, low)
        if self._exit_pending or unrecorded or hit:
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if self._has_pending():
            return

        if long_sqm and bool(self.config.enable_long) and not is_long:
            side = OrderSide.BUY
        elif short_sqm and bool(self.config.enable_short) and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._clear_bracket()
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        self._arm_bracket(close, long=side == OrderSide.BUY)
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, close = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, close)

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if is_long:
            return (self._stop_price > 0.0 and low <= self._stop_price) or (
                self._take_profit_price > 0.0 and high >= self._take_profit_price
            )
        return (self._stop_price > 0.0 and high >= self._stop_price) or (
            self._take_profit_price > 0.0 and low <= self._take_profit_price
        )

    def _rebuild_bracket(self, is_long: bool) -> bool:
        """Re-arm the percent brackets from the actual average fill (restart path)."""
        if self._has_pending():
            return True  # entry or exit still working; brackets are armed on submit
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_bracket(entry, long=is_long)
        return True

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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        del trade
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_val = self._val
        prev_signal = self._signal
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        kc = int(self.config.kc_length)
        if len(self._closes) < kc:
            return False, False
        highest = max(self._highs)
        lowest = min(self._lows)
        sma_close = sum(self._closes) / len(self._closes)
        basis_mid = ((highest + lowest) / 2.0 + sma_close) / 2.0
        self._linreg_inputs.append(close - basis_mid)
        if len(self._linreg_inputs) < kc:
            return False, False
        val = pine_linreg(list(self._linreg_inputs), 0)
        self._signal_window.append(val)
        if len(self._signal_window) < int(self.config.signal_length):
            self._val = val
            return False, False
        signal = sum(self._signal_window) / len(self._signal_window)
        self._val = val
        self._signal = signal
        logic = str(self.config.strategy_logic)
        if logic == "LazyBear":
            if prev_val is None or prev_signal is None:
                return False, False
            long_sqm = _crossed_over(prev_val, prev_signal, val, signal)
            short_sqm = _crossed_under(prev_val, prev_signal, val, signal)
        else:
            long_sqm = val >= 0.0
            short_sqm = val < 0.0
        return long_sqm, short_sqm

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        if long:
            self._stop_price = entry * (1.0 - float(self.config.long_stop_pct) / 100.0)
            self._take_profit_price = entry * (1.0 + float(self.config.long_take_pct) / 100.0)
        else:
            self._stop_price = entry * (1.0 + float(self.config.short_stop_pct) / 100.0)
            self._take_profit_price = entry * (1.0 - float(self.config.short_take_pct) / 100.0)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._linreg_inputs.clear()
        self._signal_window.clear()
        self._val = None
        self._signal = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
