from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRsi:
    """Pine ``rsi()``: SMA seed over ``period`` deltas, then Wilder RMA."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous: float | None = None
        self._gains: list[float] = []
        self._losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, source: float) -> None:
        if self._previous is None:
            self._previous = source
            return
        change = source - self._previous
        self._previous = source
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gains.append(gain)
            self._losses.append(loss)
            if len(self._gains) < self.period:
                return
            self._average_gain = sum(self._gains) / self.period
            self._average_loss = sum(self._losses) / self.period
        else:
            self._average_gain = ((self.period - 1) * self._average_gain + gain) / self.period
            self._average_loss = ((self.period - 1) * self._average_loss + loss) / self.period
        if self._average_loss == 0.0:
            self.value = 100.0 if self._average_gain > 0.0 else 50.0
        else:
            rs = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self.value = None
        self._previous = None
        self._gains.clear()
        self._losses.clear()
        self._average_gain = None
        self._average_loss = None


def percent_rank(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    current = window[-1]
    count_below = sum(1 for v in window if v < current)
    return (count_below / len(window)) * 100.0


class CrsiMaBandLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 3
    updown_rsi_length: PositiveInt = 2
    roc_rank_length: PositiveInt = 100
    ma_length: PositiveInt = 2
    entry_band: float = 40.0
    exit_band: float = 70.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.32
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 120


class CrsiMaBandLong(Strategy):
    """CRSI composite MA band cross long-only strategy.

    FMZ index 3217 (CRSI-Moving-Average-Strategy.md). Executable Pine builds
    ``crsi = avg(rsi(3), rsi(updown,2), percentrank(roc,100))`` and ``MA = sma(crsi,2)``;
    long on ``crossover(MA, 40)``, exit on ``crossunder(MA, 70)``. Pine ``profit=1 stop=1``
    tick bracket omitted; exit follows the MA crossunder signal. Source ``period: 4h``.

    Changelog 2026-08-13: CRSI ``rsi()`` legs use Pine Wilder RMA, not SMA-of-gains.
    """

    def __init__(self, config: CrsiMaBandLongConfig) -> None:
        super().__init__(config)
        self._held_bars = 0
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = max(int(config.roc_rank_length) + 5, int(config.rsi_length) + 5, 120)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._roc_values: deque[float] = deque(maxlen=int(config.roc_rank_length))
        self._crsi_values: deque[float] = deque(maxlen=int(config.ma_length) + 2)
        self._rsi_close = _WilderRsi(int(config.rsi_length))
        self._rsi_updown = _WilderRsi(int(config.updown_rsi_length))
        self._prev_updown = 0.0
        self._prev_close: float | None = None
        self._prev_ma: float | None = None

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        if self._holding_limit_reached():
            return
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and signals["exit"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if signals["entry"] and not is_long:
            self._enter(close)

    def _advance(self, close: float, *, trade: bool) -> dict[str, bool] | None:
        if self._prev_close is not None:
            if close == self._prev_close:
                updown = 0.0
            elif close > self._prev_close:
                updown = 1.0 if self._prev_updown <= 0.0 else self._prev_updown + 1.0
            else:
                updown = -1.0 if self._prev_updown >= 0.0 else self._prev_updown - 1.0
            self._prev_updown = updown
            self._rsi_updown.update(updown)
            roc = close - self._prev_close
            self._roc_values.append(roc)

        self._prev_close = close
        self._closes.append(close)
        self._rsi_close.update(close)

        prank = percent_rank(self._roc_values, int(self.config.roc_rank_length))
        if not self._rsi_close.initialized or not self._rsi_updown.initialized or prank is None:
            return None

        crsi = (float(self._rsi_close.value) + float(self._rsi_updown.value) + prank) / 3.0
        self._crsi_values.append(crsi)
        if len(self._crsi_values) < int(self.config.ma_length):
            return None

        window = list(self._crsi_values)[-int(self.config.ma_length) :]
        ma = sum(window) / len(window)
        prev_ma = self._prev_ma
        self._prev_ma = ma
        if prev_ma is None:
            return None

        entry_band = float(self.config.entry_band)
        exit_band = float(self.config.exit_band)
        entry = prev_ma <= entry_band and ma > entry_band
        exit_sig = prev_ma >= exit_band and ma < exit_band
        if not trade:
            return None
        return {"entry": entry, "exit": exit_sig}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
                strategy_slug="crsi-ma-band-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="crsi-ma-band-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._closes.clear()
        self._roc_values.clear()
        self._crsi_values.clear()
        self._rsi_close.reset()
        self._rsi_updown.reset()
        self._prev_updown = 0.0
        self._prev_close = None
        self._prev_ma = None
