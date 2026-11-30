from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smi-extreme-reversal"


class SmiExtremeReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """SMI extreme-zone mean reversion with percent risk exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    smi_lookback: PositiveInt = 5
    smi_smooth: PositiveInt = 3
    long_threshold: float = -45.0
    short_threshold: float = 45.0
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 4.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class SmiExtremeReversal(Strategy):
    """Port of FMZ Stochastic Index short-term strategy.

    Source entered whenever SMI was below -45 or above +45 with no exits
    (TradingView nets/reverses automatically). Here an opposite extreme
    closes the position; re-entry on the opposite side requires the signal
    to still hold on the next bar (not an atomic same-bar flip). Percent
    SL/TP added for risk.

    2026-08-11: fixed a warmup desync bug where an early ``return`` after
    updating ``ema_up1`` (before ``ema_up1`` was initialized) skipped the
    ``ema_dn1.update_raw`` call on those bars, making the "downside" EMA
    chain start several bars later than the "upside" chain instead of both
    advancing on every bar in lockstep, as in the source's two independent
    ``ema(...,sm2)`` calls.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    existing close-based ``stop_loss_pct`` now reads only the actual average entry
    (restart-safe) and latches: cancel orders and keep closing reduce-only until flat with
    nothing pending, with no entry on that path; a position without a strategy record is
    closed the same way. Take-profit and opposite-extreme exits are unchanged.
    """

    def __init__(self, config: SmiExtremeReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sm = config.smi_smooth
        self._hl: deque[tuple[float, float]] = deque(maxlen=config.smi_lookback)
        self.ema_up1 = ExponentialMovingAverage(sm)
        self.ema_up2 = ExponentialMovingAverage(sm)
        self.ema_dn1 = ExponentialMovingAverage(sm)
        self.ema_dn2 = ExponentialMovingAverage(sm)
        self._prev_smi: float | None = None
        self._exit_pending = False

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        smi = self._update(bar)
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(close, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if smi is None or not self.ema_up2.initialized or not self.ema_dn2.initialized:
            return
        if self._has_pending():
            return
        want_long = smi < float(self.config.long_threshold)
        want_short = smi > float(self.config.short_threshold)
        if in_position:
            # The stop above guarantees a strategy position record with a valid entry here.
            entry = self._entry_price()
            tp = float(self.config.take_profit_pct)
            if is_long:
                hit = close * 100.0 >= entry * (100.0 + tp) or want_short
            else:
                hit = close * 100.0 <= entry * (100.0 - tp) or want_long
            if hit:
                self.close_all_positions(iid, reduce_only=True)
            return
        if self.config.allow_long and want_long:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and want_short:
            self._enter(OrderSide.SELL, close)

    def _update(self, bar: Bar) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._hl.append((high, low))
        if len(self._hl) < self.config.smi_lookback:
            return None
        hh = max(h for h, _ in self._hl)
        ll = min(l for _, l in self._hl)
        mid = (hh + ll) / 2.0
        span = hh - ll
        upside = close - mid
        downside = span
        self.ema_up1.update_raw(upside)
        self.ema_dn1.update_raw(downside)
        if not self.ema_up1.initialized or not self.ema_dn1.initialized:
            return None
        self.ema_up2.update_raw(self.ema_up1.value)
        self.ema_dn2.update_raw(self.ema_dn1.value)
        if not self.ema_up2.initialized or not self.ema_dn2.initialized:
            return None
        denom = self.ema_dn2.value / 2.0
        if abs(denom) < 1e-12:
            smi = 0.0
        else:
            smi = (self.ema_up2.value / denom) * 100.0
        self._prev_smi = smi
        return smi

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * 100.0 >= entry * (100.0 + pct)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._hl.clear()
        self.ema_up1.reset()
        self.ema_up2.reset()
        self.ema_dn1.reset()
        self.ema_dn2.reset()
        self._prev_smi = None
        self._exit_pending = False
