from __future__ import annotations

import math
from collections import deque
from datetime import timedelta
from typing import Literal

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

PositionSide = Literal[-1, 0, 1]


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class RollingSma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / len(self._values)


class RollingStdev:
    """Pine ``stdev`` / ``ta.stdev(..., biased=true)``: population stdev over a rolling window."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        mean = sum(self._values) / len(self._values)
        variance = sum((item - mean) ** 2 for item in self._values) / len(self._values)
        return math.sqrt(variance)


STRATEGY_SLUG = "fve-ema-stance-flip"


class FveEmaStanceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    samples: PositiveInt = 22
    perma: PositiveInt = 40
    cintra: PositiveFloat = 0.1
    cinter: PositiveFloat = 0.1
    trade_reverse: bool = False
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FveEmaStanceFlip(Strategy):
    """FVE vs EMA(FVE) sticky long/short stance flip.

    FMZ index 3597 (Adaptive-Volatility-Finite-Volume-Elements-Strategy.md).
    Executable Pine: volume-weighted ``xFVE`` compared to ``ema(xFVE, Perma)`` for sticky
    ``pos``; ``strategy.entry`` on stance bars. Differs from index 3486 which uses direct
    MF cutoff without FVE/EMA comparison. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-17: ``stdev`` uses population divisor n.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A stance flip closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) is measured
    from the actual average entry price (``avg_px_open``) on completed bars, so it is
    rebuilt after a restart; a hit cancels open orders and latches reduce-only closing
    until flat with nothing pending. The sticky stance may re-enter on a later bar.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: FveEmaStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        samples = int(config.samples)
        self._intra_sma = RollingSma(samples)
        self._inter_sma = RollingSma(samples)
        self._intra_stdev = RollingStdev(samples)
        self._inter_stdev = RollingStdev(samples)
        self._fve_factors: deque[float] = deque(maxlen=samples)
        self._volumes: deque[float] = deque(maxlen=samples)
        self._fve_ema: float | None = None
        self._prev_hlc3: float | None = None
        self._pos: PositionSide = 0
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
        possig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if possig is None or self._has_pending():
            return

        close = bar.close.as_double()
        if possig == 1 and not is_long:
            side = OrderSide.BUY
        elif possig == -1 and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _advance(self, bar: Bar, *, trade: bool) -> PositionSide | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        hl2 = (high + low) / 2.0
        hlc3 = (high + low + close) / 3.0

        prev_hlc3 = self._prev_hlc3
        intra = math.log(high) - math.log(low) if high > 0.0 and low > 0.0 else 0.0
        inter = 0.0
        if prev_hlc3 is not None and hlc3 > 0.0 and prev_hlc3 > 0.0:
            inter = math.log(hlc3) - math.log(prev_hlc3)

        intra_sma = self._intra_sma.update(intra)
        inter_sma = self._inter_sma.update(inter)
        self._prev_hlc3 = hlc3
        if intra_sma is None or inter_sma is None:
            return None

        vintra = self._intra_stdev.update(intra_sma)
        vinter = self._inter_stdev.update(inter_sma)
        if vintra is None or vinter is None:
            return None

        cutoff = float(self.config.cintra) * vintra + float(self.config.cinter) * vinter
        tp1 = prev_hlc3 if prev_hlc3 is not None else hlc3
        mf = close - hl2 + hlc3 - tp1
        if mf > cutoff * close:
            factor = 1.0
        elif mf < -cutoff * close:
            factor = -1.0
        else:
            factor = 0.0

        self._fve_factors.append(factor * volume)
        self._volumes.append(volume)
        if len(self._fve_factors) < int(self.config.samples):
            return None

        fve_sum = sum(self._fve_factors)
        vol_sum = sum(self._volumes)
        x_fve = 0.0 if vol_sum == 0.0 else (fve_sum / vol_sum) * 100.0
        self._fve_ema = ema_next(self._fve_ema, x_fve, int(self.config.perma))
        if self._fve_ema is None:
            return None

        if x_fve > self._fve_ema:
            pos: PositionSide = 1
        elif x_fve < self._fve_ema:
            pos = -1
        else:
            pos = self._pos
        self._pos = pos

        possig: PositionSide = pos
        if self.config.trade_reverse:
            possig = -1 if pos == 1 else 1 if pos == -1 else 0

        if not trade:
            return None
        return possig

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        samples = int(self.config.samples)
        self._intra_sma = RollingSma(samples)
        self._inter_sma = RollingSma(samples)
        self._intra_stdev = RollingStdev(samples)
        self._inter_stdev = RollingStdev(samples)
        self._fve_factors.clear()
        self._volumes.clear()
        self._fve_ema = None
        self._prev_hlc3 = None
        self._pos = 0
        self._exit_pending = False
        self._deferred_entry = None
