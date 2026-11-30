from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "zlema-cross-tp"


class _ZeroLagEma:
    def __init__(self, length: int) -> None:
        self._ema1 = ExponentialMovingAverage(length)
        self._ema2 = ExponentialMovingAverage(length)

    def update(self, price: float) -> float | None:
        self._ema1.update_raw(price)
        if not self._ema1.initialized:
            return None
        self._ema2.update_raw(self._ema1.value)
        if not self._ema2.initialized:
            return None
        return self._ema1.value + (self._ema1.value - self._ema2.value)

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()


class ZlemaCrossTpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 8
    slow_length: PositiveInt = 21
    take_profit_pct: PositiveFloat = 3.0
    use_take_profit: bool = True
    allow_long: bool = True
    allow_short: bool = True
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class ZlemaCrossTp(Strategy):
    """Fast/slow Zero-Lag EMA crossover with optional percent take profit.

    FMZ index 2950 — 基于Zero-Lag-EMA的趋势跟踪策略Zero-Lag-EMA-Trend-Following-Strategy.md.
    Pine ZLEMA is ``ema1 + (ema1 - ema2)`` with nested EMAs on the same length.
    Default exits use take profit only (``isTP=true``, trailing stop and stop loss off).
    Same-bar ``strategy.entry`` flips on reverse cross; GMA/Fib volatility plots are omitted.

    2026-08-12: ``avg_px_open`` is already a float — use ``float(...)``, not ``.as_double()``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replaces Pine
    percent-of-equity sizing). A flip closes reduce-only first and opens only once
    flat with no working orders. The source default has no stop, so a
    ``stop_loss_pct`` loss exit (not in the source) from the actual average fill is
    checked on completed bars; it cancels orders and latches reduce-only closes
    until actually flat.
    """

    def __init__(self, config: ZlemaCrossTpConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = _ZeroLagEma(int(config.fast_length))
        self._slow = _ZeroLagEma(int(config.slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price = 0.0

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
            self._advance_indicators(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance_indicators(bar.close.as_double())
        # A staged flip that could not open before the next bar is stale.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self._exit_pending or self._pct_stop_due(is_long, is_short, high, low):
            self._entry_price = 0.0
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        position_open = is_long or is_short
        close_sent = False

        if self.config.use_take_profit:
            entry = self._average_entry() or self._entry_price
            if entry > 0.0:
                tp_ratio = float(self.config.take_profit_pct) / 100.0
                if is_long and not long_sig and close > entry * (1.0 + tp_ratio):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry_price = 0.0
                    close_sent = True
                    is_long = False
                elif is_short and not short_sig and close < entry * (1.0 - tp_ratio):
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._entry_price = 0.0
                    close_sent = True
                    is_short = False

        if long_sig and self.config.allow_long and not is_long:
            self._open_or_stage(
                OrderSide.BUY, close, position_open=position_open, close_sent=close_sent,
            )
        elif short_sig and self.config.allow_short and not is_short:
            self._open_or_stage(
                OrderSide.SELL, close, position_open=position_open, close_sent=close_sent,
            )

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._entry_price = price

    def _pct_stop_due(self, is_long: bool, is_short: bool, high: float, low: float) -> bool:
        """Added loss exit: completed bar beyond stop_loss_pct from the actual average fill.

        A position without a usable average fill (e.g. after a restart) fails closed.
        """
        if not (is_long or is_short):
            return False
        average = self._average_entry()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _advance_indicators(self, close: float) -> tuple[bool, bool]:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        long_sig = short_sig = False
        if (
            prev_fast is not None
            and prev_slow is not None
            and fast is not None
            and slow is not None
        ):
            cross_up = prev_fast <= prev_slow and fast > slow
            cross_dn = prev_fast >= prev_slow and fast < slow
            if self.config.trade_reverse:
                cross_up, cross_dn = cross_dn, cross_up
            long_sig = cross_up
            short_sig = cross_dn
        if fast is not None:
            self._prev_fast = fast
        if slow is not None:
            self._prev_slow = slow
        return long_sig, short_sig

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._open(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._entry_price = 0.0
        self._pending_entry = None
        self._exit_pending = False
