from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "sma-rsi-multi-exit-long"


class SmaRsiMultiExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 14
    slow_ma_length: PositiveInt = 14
    stop_ma_length: PositiveInt = 7
    rsi_length: PositiveInt = 14
    rsi_exit_level: float = 70.0
    rsi_max_level: float = 75.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39


class SmaRsiMultiExitLong(Strategy):
    """Long on close crossing above slow SMA with RSI and SMA stop exits.

    FMZ index 3223 — SMA-and-RSI-Long-Only-Strategy.md. Entry on
    ``crossover(close, slow SMA)``. Exits on RSI crossing under 70, RSI above 75,
    close crossing under SMA(low,7), or close crossing under fast SMA. Long-only.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Unused ma200 plot omitted.

    Strategy Refactor V3 (2026-09-26): the single long opening goes only through the
    shared managed capital-fraction decision with the Runtime exposure snapshot (the
    preset account-balance ``notional_fraction`` 0.3 maps to ``leverage x
    order_fraction``). The source exits are signals only, so V3 adds ``stop_loss_pct``
    from the actual average fill on completed bars; a hit latches (cancel orders, keep
    closing reduce-only) until flat with nothing pending. The Nautilus RSI value is on a
    0-1 scale while the RSI exit levels are 0-100 (port behaviour kept unchanged; see
    manifest limitations).
    """

    def __init__(self, config: SmaRsiMultiExitLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        self._fast = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow = SimpleMovingAverage(int(config.slow_ma_length))
        self._stop_low = SimpleMovingAverage(int(config.stop_ma_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_slow: float | None = None
        self._prev_fast: float | None = None
        self._prev_stop_low: float | None = None
        self._prev_rsi: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = in_position = False
        if signals is None:
            return
        if in_position:
            if is_long and signals["exit_long"]:
                self.close_all_positions(iid, reduce_only=True)
            return
        if not signals["long"] or self._has_pending():
            return
        self._enter(OrderSide.BUY, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        flags = self._advance(bar, trade=True)
        if flags is None:
            return None
        entry_sig, exit_sig = flags
        return {"long": entry_sig, "short": False, "exit_long": exit_sig, "exit_short": False}

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_slow = self._prev_slow
        prev_fast = self._prev_fast
        prev_stop_low = self._prev_stop_low
        prev_rsi = self._prev_rsi
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._stop_low.update_raw(low)
        self._rsi.update_raw(close)
        if (
            not self._fast.initialized
            or not self._slow.initialized
            or not self._stop_low.initialized
            or not self._rsi.initialized
            or prev_close is None
            or prev_slow is None
            or prev_fast is None
            or prev_stop_low is None
            or prev_rsi is None
        ):
            if self._slow.initialized:
                self._prev_slow = float(self._slow.value)
            if self._fast.initialized:
                self._prev_fast = float(self._fast.value)
            if self._stop_low.initialized:
                self._prev_stop_low = float(self._stop_low.value)
            if self._rsi.initialized:
                self._prev_rsi = float(self._rsi.value)
            self._prev_close = close
            return None

        slow = float(self._slow.value)
        fast = float(self._fast.value)
        stop_low = float(self._stop_low.value)
        rsi = float(self._rsi.value)
        entry_sig = crossed_over(prev_close, prev_slow, close, slow)
        exit_sig = (
            crossed_under(prev_rsi, float(self.config.rsi_exit_level), rsi, float(self.config.rsi_exit_level))
            or rsi > float(self.config.rsi_max_level)
            or crossed_under(prev_close, prev_stop_low, close, stop_low)
            or crossed_under(prev_close, prev_fast, close, fast)
        )
        self._prev_close = close
        self._prev_slow = slow
        self._prev_fast = fast
        self._prev_stop_low = stop_low
        self._prev_rsi = rsi
        return entry_sig, exit_sig

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 percent loss exit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl)
        return high >= entry * (100.0 + sl)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._stop_low.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_slow = None
        self._prev_fast = None
        self._prev_stop_low = None
        self._prev_rsi = None
        self._exit_pending = False
