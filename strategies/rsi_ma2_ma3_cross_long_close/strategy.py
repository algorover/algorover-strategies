from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "rsi-ma2-ma3-cross-long-close"


class _Wma:
    def __init__(self, length: int) -> None:
        self.length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value = 0.0
        self.initialized = False

    def update(self, value: float) -> None:
        self._values.append(value)
        window = list(self._values)
        weights = range(1, len(window) + 1)
        self.value = sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)
        self.initialized = len(window) >= self.length

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0
        self.initialized = False


class RsiMa2Ma3CrossLongCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    ma2_length: PositiveInt = 50
    ma3_length: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiMa2Ma3CrossLongClose(Strategy):
    """Long on EMA/WMA crossover of RSI; close on opposite cross.

    FMZ index 3850 (Dynamic-RSI-Quantitative-Trading-Strategy-with-Multiple-Moving-Average-Crossover.md).
    Executable Pine: ``ta.crossover(ma2, ma3)`` on RSI opens long; ``ta.crossunder`` closes.
    MA2 default EMA(50), MA3 default WMA(100) on Wilder RSI(14). Divergence plots omitted.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The account-balance ``notional_fraction`` is
      replaced by the shared capital-fraction decision against the Runtime exposure
      snapshot. Added ``stop_loss_pct`` from the actual average entry on completed bars
      with a persistent exit latch; a position without a strategy position record
      (restart) is closed through the latch.
    """

    def __init__(self, config: RsiMa2Ma3CrossLongCloseConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= float(config.stop_loss_pct) < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._ma2 = ExponentialMovingAverage(int(config.ma2_length))
        self._ma3 = _Wma(int(config.ma3_length))
        self._prev_ma2: float | None = None
        self._prev_ma3: float | None = None
        self._exit_pending = False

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        enter_long, close_long = self._advance(bar=bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending():
            return
        if close_long and in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not in_position:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool]:
        del trade
        prev_ma2 = self._prev_ma2
        prev_ma3 = self._prev_ma3
        self._rsi.update_raw(bar.close.as_double())
        enter_long = close_long = False
        if not self._rsi.initialized:
            return enter_long, close_long
        rsi_val = float(self._rsi.value)
        self._ma2.update_raw(rsi_val)
        self._ma3.update(rsi_val)
        if self._ma2.initialized and self._ma3.initialized:
            ma2_val = float(self._ma2.value)
            ma3_val = float(self._ma3.value)
            if prev_ma2 is not None and prev_ma3 is not None:
                enter_long = prev_ma2 <= prev_ma3 and ma2_val > ma3_val
                close_long = prev_ma2 >= prev_ma3 and ma2_val < ma3_val
            self._prev_ma2 = ma2_val
            self._prev_ma3 = ma3_val
        return enter_long, close_long

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._prev_ma2 = None
        self._prev_ma3 = None
        self._exit_pending = False
