from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _PineRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._pending: list[float] = []

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._pending.clear()


class _PineDmi:
    """Pine v4 ``dmi(dilen, adxlen)`` plus/minus outputs."""

    def __init__(self, dilen: int) -> None:
        self._tr_rma = _PineRma(dilen)
        self._plus_rma = _PineRma(dilen)
        self._minus_rma = _PineRma(dilen)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        truerange = self._tr_rma.update(tr)
        plus = self._plus_rma.update(plus_dm)
        minus = self._minus_rma.update(minus_dm)
        if truerange is None or plus is None or minus is None or truerange == 0.0:
            return
        self.plus_di = 100.0 * plus / truerange
        self.minus_di = 100.0 * minus / truerange
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self._initialized = False


STRATEGY_SLUG = "dmi-sideways-bb-revert-long"


def _stop_hit(avg_entry_price: float | None, low: float, stop_loss_pct: float) -> bool:
    """Long stop from the actual average fill; an unknown entry price fails closed."""
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    return low <= avg_entry_price * (1.0 - stop_loss_pct / 100.0)


class DmiSidewaysBbRevertLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    dmi_length: PositiveInt = 14
    dmi_spread_max: PositiveFloat = 20.0
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class DmiSidewaysBbRevertLong(Strategy):
    """Sideways DMI filter with Bollinger lower-cross long.

    FMZ index 3572 (Breakout-Bollinger-Bands-Oscillation-Trading-Strategy.md).
    Executable Pine is long-only: ``sideways = abs(+DI - -DI) < 20``;
    ``strategy.entry`` on ``crossover(close, lower)``; ``strategy.close`` on
    ``crossunder(close, upper)``. Short leg in overview omitted. Source
    ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Managed runtime: one long position sized by ``capital_fraction_decision``
    against the Runtime exposure snapshot. A ``stop_loss_pct`` stop from the
    actual average fill latches a reduce-only exit until flat with no orders.
    """

    def __init__(self, config: DmiSidewaysBbRevertLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._dmi = _PineDmi(int(config.dmi_length))
        self._basis = SimpleMovingAverage(int(config.bb_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None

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
        signals = self._advance(bar, trade=True)
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        if self._exit_pending or (is_long and self._stop_required(bar)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if signals is None:
            return

        close = bar.close.as_double()
        sideways, long_entry, long_exit = signals

        if is_long and long_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if sideways and long_entry and not is_long:
            self._enter(OrderSide.BUY, close)

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _bands(self) -> tuple[float, float, float] | None:
        if self._basis.value is None or len(self._closes) < int(self.config.bb_length):
            return None
        window = list(self._closes)[-int(self.config.bb_length) :]
        dev = float(self.config.bb_mult) * pstdev(window)
        basis = float(self._basis.value)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._dmi.update(high, low, close)
        self._closes.append(close)
        self._basis.update_raw(close)
        bands = self._bands()
        if bands is None or not self._dmi.initialized:
            return None

        _, upper, lower = bands
        sideways = abs(self._dmi.plus_di - self._dmi.minus_di) < float(
            self.config.dmi_spread_max
        )
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        long_entry = (
            prev_close is not None
            and prev_lower is not None
            and prev_close <= prev_lower
            and close > lower
        )
        long_exit = (
            prev_close is not None
            and prev_upper is not None
            and prev_close >= prev_upper
            and close < upper
        )
        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper

        if not trade:
            return None
        return sideways, long_entry, long_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._dmi.reset()
        self._closes.clear()
        self._basis.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
