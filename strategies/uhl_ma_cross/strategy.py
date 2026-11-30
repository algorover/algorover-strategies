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


STRATEGY_SLUG = "uhl-ma-cross"


def _population_variance(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return sum((x - mean) ** 2 for x in values) / len(values)


class _UhlMaSystem:
    def __init__(self, length: int) -> None:
        self._length = length
        self._src_hist: deque[float] = deque(maxlen=length)
        self.cma: float | None = None
        self.cts: float | None = None

    def update(self, src: float) -> tuple[float | None, float | None]:
        # Pine updates every bar: before ``sma``/``variance`` are ready, ``ka`` stays 0
        # so ``cma`` is na, while ``kb`` stays 0 so ``cts`` freezes at the first src
        # via ``nz(cts[1], src)``. Match that seed before the window fills.
        if self.cts is None:
            self.cts = src
        self._src_hist.append(src)
        if len(self._src_hist) < self._length:
            return None, None

        sma = sum(self._src_hist) / len(self._src_hist)
        var = _population_variance(self._src_hist)
        if var is None:
            return None, None

        # ``pow(nz(sma - cma[1]), 2)`` is 0 when prior CMA is na (first ready bar).
        if self.cma is None:
            secma = 0.0
            prior_cma = src
        else:
            prior_cma = self.cma
            secma = (sma - prior_cma) ** 2
        prior_cts = self.cts
        sects = (src - prior_cts) ** 2
        ka = (1.0 - var / secma) if var < secma and secma > 0.0 else 0.0
        kb = (1.0 - var / sects) if var < sects and sects > 0.0 else 0.0
        self.cma = ka * sma + (1.0 - ka) * prior_cma
        self.cts = kb * src + (1.0 - kb) * prior_cts
        return self.cma, self.cts

    def reset(self) -> None:
        self._src_hist.clear()
        self.cma = self.cts = None


class UhlMaCrossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 100
    warmup_days: PositiveInt = 120
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class UhlMaCross(Strategy):
    """Uhl corrected MA (CMA) versus corrected trend step (CTS) cross flips.

    FMZ index 2936 Pine: ``crossover(cts, cma)`` long, ``crossunder(cts, cma)``
    short flips (V3: close reduce-only first, open once flat). Equity plot / cap logic is omitted.
    ``order_fraction`` of initial capital x leverage replaces Pine fixed-capital sizing.

    2026-08-12: Seed CMA/CTS like Pine (pre-window CTS freeze at first src;
    first ready CMA uses ``nz(cma[1], src)`` with ``secma=0``), not SMA.
    """

    def __init__(self, config: UhlMaCrossConfig) -> None:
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
        self._system = _UhlMaSystem(int(config.length))
        self._prev_cma: float | None = None
        self._prev_cts: float | None = None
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
            cma, cts = self._system.update(data.close.as_double())
            if cma is not None and cts is not None:
                self._prev_cma, self._prev_cts = cma, cts

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._route(bar, self._advance(bar))

    def _advance(self, bar: Bar) -> int:
        """Return +1 on a CTS/CMA crossover, -1 on a crossunder, else 0."""
        prev_cma, prev_cts = self._prev_cma, self._prev_cts
        cma, cts = self._system.update(bar.close.as_double())
        if cma is None or cts is None:
            return 0
        buy = prev_cts is not None and prev_cma is not None and prev_cts <= prev_cma and cts > cma
        sell = prev_cts is not None and prev_cma is not None and prev_cts >= prev_cma and cts < cma
        self._prev_cma, self._prev_cts = cma, cts
        return 1 if buy else -1 if sell else 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _route(self, bar: Bar, direction: int) -> None:
        """V3 routing: exit latch, percent stop, then close-first reversals."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit(True)
            return
        if direction == 0 or self._has_pending():
            return
        side = OrderSide.BUY if direction > 0 else OrderSide.SELL
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _on_flat(self) -> None:
        """No per-position state to clear."""

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._system.reset()
        self._prev_cma = self._prev_cts = None
