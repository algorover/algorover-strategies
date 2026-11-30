from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        if self.value is None:
            self._seed.append(tr)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + tr) / self.period
        self._prev_close = close

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._prev_close = None


class AtrTrapBaselineGridLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lookback_length: PositiveInt = 14
    atr_multiple: PositiveFloat = 1.4
    counter_trend: bool = True
    max_grid_legs: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 60


class AtrTrapBaselineGridLong(Strategy):
    """ATR trap baseline ladder with limit-style grid entries and exits.

    FMZ index 4784 (Gradient-Reversal-Trading-Strategy.md / Pine ``TrapTrading``).
    Counter-trend control points set a stepline baseline; ATR multiples form trap
    bands. Default ``buySide`` long ladder uses limit entries at baseline and
    lower bands with paired upper-band exits (Pine ``qty=1`` per leg). Bar fills
    approximate limit touches via high/low. Source ``period: 1d``.
    """

    def __init__(self, config: AtrTrapBaselineGridLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.lookback_length)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._m1_abs: deque[float] = deque(maxlen=length)
        self._atr = _WilderAtr(length)
        self._baseline: float | None = None
        self._exit_legs: list[float] = []
        self._entry_price = 0.0
        self._hold_bars = 0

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
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        length = int(self.config.lookback_length)

        self._closes.append(close)
        self._atr.update(high, low, close)

        if len(self._closes) <= length or not self._atr.initialized:
            return None

        close_lag = self._closes[-(length + 1)]
        m1 = close - close_lag
        abs_m1 = abs(m1)
        self._m1_abs.append(abs_m1)

        if len(self._m1_abs) == length:
            if self.config.counter_trend:
                control_point = abs_m1 <= min(self._m1_abs)
            else:
                control_point = abs_m1 >= max(self._m1_abs)
            if control_point:
                self._baseline = (close + close_lag) / 2.0

        if self._baseline is None:
            return None

        assert self._atr.value is not None
        atr = self._atr.value * float(self.config.atr_multiple)
        baseline = self._baseline
        up_lines = [baseline + atr * level for level in range(1, 11)]
        down_lines = [baseline - atr * level for level in range(1, 11)]

        state = {
            "baseline": baseline,
            "line1_up": up_lines[0],
            "line2_up": up_lines[1],
            "line1_down": down_lines[0],
        }

        if not trade or self._has_pending():
            return state

        if self._exit_legs:
            self._hold_bars += 1
            stop_hit = close <= self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if stop_hit or self._hold_bars >= int(self.config.max_hold_bars):
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._exit_legs.clear()
                self._entry_price = 0.0
                self._hold_bars = 0
                return state

        remaining = list(self._exit_legs)
        for target in list(self._exit_legs):
            if high >= target:
                self._reduce(OrderSide.SELL, active_leg_count=len(self._exit_legs))
                remaining.pop(0)
                break
        self._exit_legs = remaining

        entry_prices = [baseline, *down_lines]
        exit_for_level = [
            up_lines[1],
            up_lines[0],
            baseline,
            *down_lines[:8],
        ]
        for level, entry_price in enumerate(entry_prices[: int(self.config.max_grid_legs)]):
            if len(self._exit_legs) > level:
                continue
            if low <= entry_price:
                quantity = self._qty(close)
                if quantity is None:
                    return state
                if not self._exit_legs:
                    self._entry_price = close
                    self._hold_bars = 0
                self._add(OrderSide.BUY, quantity)
                self._exit_legs.append(exit_for_level[level])
                break

        return state

    def _add(self, side: OrderSide, quantity) -> None:
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _reduce(self, side: OrderSide, *, active_leg_count: int) -> None:
        quantity = self._reduce_quantity(active_leg_count)
        if quantity is None:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _reduce_quantity(self, active_leg_count: int) -> Quantity | None:
        """Derive one reduce-only leg from the live net position quantity."""
        if self.instrument is None or active_leg_count <= 0:
            return None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        net_quantity = sum(position.quantity.as_double() for position in positions)
        if net_quantity <= 0.0:
            return None
        quantity = self.instrument.make_qty(
            net_quantity / active_leg_count,
            round_down=True,
        )
        return quantity if quantity.as_double() > 0.0 else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
            emit_order_sizing_approved(
                strategy_slug="atr-trap-baseline-grid-long",
                instrument_id=str(self.config.instrument_id),
                context={
                    "initial_capital": decision.initial_capital,
                    "leverage": decision.leverage,
                    "order_fraction": decision.order_fraction,
                    "target_notional": decision.target_notional,
                    "quantity": quantity.as_double(),
                    "actual_notional": minimums.actual_notional,
                },
            )
            return quantity
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-trap-baseline-grid-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._m1_abs.clear()
        self._atr.reset()
        self._baseline = None
        self._exit_legs.clear()
        self._entry_price = 0.0
        self._hold_bars = 0
