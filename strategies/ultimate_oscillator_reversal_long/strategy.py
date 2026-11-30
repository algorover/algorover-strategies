from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "ultimate-oscillator-reversal-long"


def _smma(prev: float | None, value: float, length: int, seed_sum: float, seed_count: int) -> tuple[float | None, float, int]:
    if prev is not None:
        return prev * (length - 1) / length + value / length, seed_sum, seed_count
    seed_sum += value
    seed_count += 1
    if seed_count < length:
        return None, seed_sum, seed_count
    return seed_sum / length, 0.0, 0


class UltimateOscillatorReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length1: PositiveInt = 5
    length2: PositiveInt = 10
    length3: PositiveInt = 15
    buy_line: PositiveFloat = 45.0
    exit_line: PositiveFloat = 70.0
    oversold_cross: PositiveFloat = 30.0
    stop_loss_pct: PositiveFloat = 3.0
    entry_window_bars: PositiveInt = 3
    smma_mid_length: PositiveInt = 20
    smma_slow_length: PositiveInt = 50
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class UltimateOscillatorReversalLong(Strategy):
    """Ultimate Oscillator oversold crossover long with SMMA filter.

    FMZ index 3588 (Long-Reversal-Strategy-Based-on-Ultimate-Oscillator.md).
    ``longCond = crossover(uo, buy_line) or crossover(uo, 30)``; entry when
    ``close > open``, ``barssince(longCond) <= 3``, flat, and ``smma(hl2,20) > smma(hl2,50)``.
    Full exit on ``crossunder(uo, exit_line)``; stop when ``close < avg*(1-sl%)`` and
    ``uo < exit_line``. ``takeProfit`` partial leg omitted (Pine default false).
    Unused VWAP/Alligator jaw/plot inputs omitted. Source ``period: 5m`` →
    ``5-MINUTE-LAST-EXTERNAL``. ``order_fraction`` of initial capital x leverage replaces
    Pine risk-based qty. V3: the stop uses the actual average fill, and a stop or a
    net position without a strategy position record latches reduce-only closes.
    """

    def __init__(self, config: UltimateOscillatorReversalLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        l1, l2, l3 = int(config.length1), int(config.length2), int(config.length3)
        self._bp_hist1: deque[float] = deque(maxlen=l1)
        self._tr_hist1: deque[float] = deque(maxlen=l1)
        self._bp_hist2: deque[float] = deque(maxlen=l2)
        self._tr_hist2: deque[float] = deque(maxlen=l2)
        self._bp_hist3: deque[float] = deque(maxlen=l3)
        self._tr_hist3: deque[float] = deque(maxlen=l3)
        self._prev_close: float | None = None
        self._prev_uo: float | None = None
        self._smma_mid: float | None = None
        self._smma_slow: float | None = None
        self._smma_mid_seed_sum = 0.0
        self._smma_mid_seed_count = 0
        self._smma_slow_seed_sum = 0.0
        self._smma_slow_seed_count = 0
        self._bars_since_long_cond: int | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        state = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long):
            return
        if state is None:
            return
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        if is_long:
            if self._stop_hit(close, state["uo"]):
                self._latch_exit(True)
                return
            if state["exit_signal"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if self._has_pending():
            return
        if (
            not is_long
            and close > open_
            and state["bars_since_long_cond"] is not None
            and state["bars_since_long_cond"] <= int(self.config.entry_window_bars)
            and state["smma_mid"] is not None
            and state["smma_slow"] is not None
            and state["smma_mid"] > state["smma_slow"]
        ):
            self._open(OrderSide.BUY, close)

    def _stop_hit(self, close: float, uo: float) -> bool:
        """Source stop: UO below exit_line and close below the actual average fill by stop_loss_pct.

        Restart-safe (reads avg_px_open); a net position without a strategy record exits.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        return uo < float(self.config.exit_line) and close * 100.0 < entry * (100.0 - pct)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        hl2 = (high + low) / 2.0
        prev_close = self._prev_close
        prev_uo = self._prev_uo
        if prev_close is None:
            prev_close = close
        high_ = max(high, prev_close)
        low_ = min(low, prev_close)
        bp = close - low_
        tr = high_ - low_
        self._bp_hist1.append(bp)
        self._tr_hist1.append(tr)
        self._bp_hist2.append(bp)
        self._tr_hist2.append(tr)
        self._bp_hist3.append(bp)
        self._tr_hist3.append(tr)
        self._smma_mid, self._smma_mid_seed_sum, self._smma_mid_seed_count = _smma(
            self._smma_mid,
            hl2,
            int(self.config.smma_mid_length),
            self._smma_mid_seed_sum,
            self._smma_mid_seed_count,
        )
        self._smma_slow, self._smma_slow_seed_sum, self._smma_slow_seed_count = _smma(
            self._smma_slow,
            hl2,
            int(self.config.smma_slow_length),
            self._smma_slow_seed_sum,
            self._smma_slow_seed_count,
        )
        l1, l2, l3 = int(self.config.length1), int(self.config.length2), int(self.config.length3)
        if (
            len(self._bp_hist1) < l1
            or len(self._bp_hist2) < l2
            or len(self._bp_hist3) < l3
        ):
            self._prev_close = close
            return None
        avg1 = sum(self._bp_hist1) / sum(self._tr_hist1) if sum(self._tr_hist1) > 0 else 0.0
        avg2 = sum(self._bp_hist2) / sum(self._tr_hist2) if sum(self._tr_hist2) > 0 else 0.0
        avg3 = sum(self._bp_hist3) / sum(self._tr_hist3) if sum(self._tr_hist3) > 0 else 0.0
        uo = 100.0 * (4.0 * avg1 + 2.0 * avg2 + avg3) / 7.0
        long_cond = False
        if prev_uo is not None:
            buy_line = float(self.config.buy_line)
            oversold = float(self.config.oversold_cross)
            long_cond = (
                prev_uo <= buy_line and uo > buy_line
            ) or (
                prev_uo <= oversold and uo > oversold
            )
        if long_cond:
            self._bars_since_long_cond = 0
        elif self._bars_since_long_cond is not None:
            self._bars_since_long_cond += 1
        exit_signal = False
        if prev_uo is not None:
            exit_line = float(self.config.exit_line)
            exit_signal = prev_uo >= exit_line and uo < exit_line
        self._prev_close = close
        self._prev_uo = uo
        if not trade:
            return None
        if self._smma_mid is None or self._smma_slow is None:
            return None
        return {
            "uo": uo,
            "exit_signal": exit_signal,
            "bars_since_long_cond": self._bars_since_long_cond,
            "smma_mid": self._smma_mid,
            "smma_slow": self._smma_slow,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Submit one opening market order sized by the shared V3 contract."""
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
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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
        self._exit_pending = False
        self._deferred_entry = None
        self._bp_hist1.clear()
        self._tr_hist1.clear()
        self._bp_hist2.clear()
        self._tr_hist2.clear()
        self._bp_hist3.clear()
        self._tr_hist3.clear()
        self._prev_close = None
        self._prev_uo = None
        self._smma_mid = None
        self._smma_slow = None
        self._smma_mid_seed_sum = 0.0
        self._smma_mid_seed_count = 0
        self._smma_slow_seed_sum = 0.0
        self._smma_slow_seed_count = 0
        self._bars_since_long_cond = None
