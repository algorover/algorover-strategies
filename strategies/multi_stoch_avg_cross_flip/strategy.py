from __future__ import annotations

from collections import deque
from datetime import timedelta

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

STRATEGY_SLUG = "multi-stoch-avg-cross-flip"
MIN_STOP_LOSS_PCT = 0.1


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _SimpleMovingAverage:
    def __init__(self, period: int) -> None:
        self._period = period
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self._period

    @property
    def value(self) -> float:
        return sum(self._values) / len(self._values)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if not self.initialized:
            return None
        return self.value

    def reset(self) -> None:
        self._values.clear()


class _PineStochChain:
    """Pine ``sma(stoch(...), k_smooth)`` then ``sma(k, d_period)``."""

    def __init__(self, stoch_period: int, k_smooth: int, d_period: int) -> None:
        self._stoch_period = stoch_period
        self._highs: deque[float] = deque(maxlen=stoch_period)
        self._lows: deque[float] = deque(maxlen=stoch_period)
        self._k_sma = _SimpleMovingAverage(k_smooth)
        self._d_sma = _SimpleMovingAverage(d_period)
        self.k = 0.0
        self.d = 0.0

    @property
    def initialized(self) -> bool:
        return self._d_sma.initialized

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._stoch_period:
            return
        highest = max(self._highs)
        lowest = min(self._lows)
        if highest == lowest:
            raw = 50.0
        else:
            raw = 100.0 * (close - lowest) / (highest - lowest)
        k_smoothed = self._k_sma.update(raw)
        if k_smoothed is None:
            return
        self.k = k_smoothed
        d_val = self._d_sma.update(k_smoothed)
        if d_val is not None:
            self.d = d_val

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._k_sma.reset()
        self._d_sma.reset()
        self.k = 0.0
        self.d = 0.0


class MultiStochAvgCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiStochAvgCrossFlip(Strategy):
    """Average of five stochastic K/D chains crossover flip.

    FMZ index 4038 (Multi-Timeframe-Stochastic-Crossover-Strategy.md). 2026-08-18 review:
    Pine ``avg(k,k1,k2,k3,k4,k4)`` / ``avg(d,...,d4,d4)`` double-weights the longest chain.
    Five stochastic
    chains with Pine default lengths; Kavg and Davg follow that six-term average.
    Entry when bullish cross timestamp overtakes bearish (``crossover(last_long,
    last_short)``). Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    source defines no loss exit; a percent stop from the actual average entry
    (``stop_loss_pct``) is checked on completed signal bars and latches: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MultiStochAvgCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._chains = [
            _PineStochChain(55, 13, 34),
            _PineStochChain(89, 8, 55),
            _PineStochChain(144, 5, 89),
            _PineStochChain(233, 3, 144),
            _PineStochChain(377, 2, 233),
        ]
        self._prev_kavg: float | None = None
        self._prev_davg: float | None = None
        self._last_long_ts = 0
        self._last_short_ts = 0
        self._prev_last_long_ts = 0
        self._prev_last_short_ts = 0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not long_sig and not short_sig):
            return
        close = bar.close.as_double()
        # Opposite signal closes first; the new side opens only when flat.
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        for chain in self._chains:
            chain.update(high, low, close)
        if not all(chain.initialized for chain in self._chains):
            return False, False
        ks = [chain.k for chain in self._chains]
        ds = [chain.d for chain in self._chains]
        kavg = (sum(ks) + ks[-1]) / 6.0
        davg = (sum(ds) + ds[-1]) / 6.0
        prev_k = self._prev_kavg
        prev_d = self._prev_davg
        cross_up = (
            prev_k is not None
            and prev_d is not None
            and _crossed_over(prev_k, prev_d, kavg, davg)
        )
        cross_dn = (
            prev_k is not None
            and prev_d is not None
            and _crossed_under(prev_k, prev_d, kavg, davg)
        )
        self._prev_last_long_ts = self._last_long_ts
        self._prev_last_short_ts = self._last_short_ts
        if cross_up:
            self._last_long_ts = bar.ts_event
        if cross_dn:
            self._last_short_ts = bar.ts_event
        long_sig = short_sig = False
        if trade:
            long_sig = _crossed_over(
                float(self._prev_last_long_ts),
                float(self._prev_last_short_ts),
                float(self._last_long_ts),
                float(self._last_short_ts),
            )
            short_sig = _crossed_over(
                float(self._prev_last_short_ts),
                float(self._prev_last_long_ts),
                float(self._last_short_ts),
                float(self._last_long_ts),
            )
        self._prev_kavg = kavg
        self._prev_davg = davg
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self._deferred_entry = None
        for chain in self._chains:
            chain.reset()
        self._prev_kavg = None
        self._prev_davg = None
        self._last_long_ts = 0
        self._last_short_ts = 0
        self._prev_last_long_ts = 0
        self._prev_last_short_ts = 0
