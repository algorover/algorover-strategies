from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kdj-bcwsma-cross-long-sl"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class _BcwsmaKdj:
    """Pine BCWSMA KDJ with ilong/k_isig/d_isig and weight=1."""

    def __init__(self, ilong: int, k_isig: int, d_isig: int) -> None:
        self.ilong = ilong
        self.k_isig = k_isig
        self.d_isig = d_isig
        self.highs: deque[float] = deque(maxlen=ilong)
        self.lows: deque[float] = deque(maxlen=ilong)
        self._pk: float | None = None
        self._pd: float | None = None
        self._pj: float | None = None

    @property
    def initialized(self) -> bool:
        return self._pj is not None

    @property
    def p_k(self) -> float | None:
        return self._pk

    @property
    def p_d(self) -> float | None:
        return self._pd

    @property
    def p_j(self) -> float | None:
        return self._pj

    def update(self, high: float, low: float, close: float) -> tuple[float, float, float] | None:
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.ilong:
            return None
        highest = max(self.highs)
        lowest = min(self.lows)
        if highest == lowest:
            return None
        rsv = 100.0 * (close - lowest) / (highest - lowest)
        self._pk = self._bcwsma(rsv, self.k_isig, self._pk)
        self._pd = self._bcwsma(self._pk, self.d_isig, self._pd)
        self._pj = 3.0 * self._pk - 2.0 * self._pd
        return self._pk, self._pd, self._pj

    @staticmethod
    def _bcwsma(source: float, length: int, previous: float | None) -> float:
        if previous is None:
            return source
        return (source + (length - 1) * previous) / length

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self._pk = None
        self._pd = None
        self._pj = None


class KdjBcwsmaCrossLongSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Source inputs plus the managed capital-fraction sizing contract.

    The legacy ``notional_fraction`` of account balance is replaced by
    ``initial_capital * leverage * order_fraction`` opening notional, capped by
    Runtime current equity, open gross exposure and reserved opening orders.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    ilong: PositiveInt = 90
    k_isig: PositiveInt = 3
    d_isig: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class KdjBcwsmaCrossLongSl(Strategy):
    """Long-only BCWSMA KDJ J/D cross with percent stop.

    FMZ index 3907 (Multi-Indicator-Optimized-KDJ-Trend-Crossover-Strategy-Based-on-Dynamic-Stochastic-Pattern-Trading-System.md).
    Enter on ``crossover(pJ, pD)``; exit on ``crossover(pD, pJ)``; 5% stop from average entry.
    Pine date filter omitted. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    A stop breach latches a reduce-only exit until the account is actually flat
    with no pending orders; no entry is submitted on that path.
    """

    def __init__(self, config: KdjBcwsmaCrossLongSlConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._kdj = _BcwsmaKdj(int(config.ilong), int(config.k_isig), int(config.d_isig))
        self._stop_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        signals = self._advance(bar, trade=True)

        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or (is_long and self._stop_breached(low)):
            self._latch_risk_exit(is_long)
            return

        if signals is None or self._has_pending():
            return
        enter_long, exit_long = signals
        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = 0.0
        elif enter_long and not is_long:
            self._enter(close)
            self._refresh_stop(fallback_entry=close)

    def _stop_breached(self, low: float) -> bool:
        """Return whether the completed bar traded through the entry-price stop."""
        entry = self._average_entry()
        if entry is None:
            # Position reported without an average entry: fail safe to exit.
            return True
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._stop_price = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        prev_d = self._kdj.p_d
        prev_j = self._kdj.p_j
        values = self._kdj.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if values is None or prev_d is None or prev_j is None:
            return None
        _, current_d, current_j = values
        if not trade:
            return (False, False)
        enter_long = _crossed_over(prev_j, prev_d, current_j, current_d)
        exit_long = _crossed_over(prev_d, prev_j, current_d, current_j)
        return enter_long, exit_long

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _refresh_stop(self, *, fallback_entry: float | None = None) -> None:
        entry = self._average_entry() or fallback_entry
        if entry is None or entry <= 0.0:
            self._stop_price = 0.0
            return
        self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
                reduce_only=False,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self._kdj.reset()
        self._stop_price = 0.0
        self._exit_pending = False
