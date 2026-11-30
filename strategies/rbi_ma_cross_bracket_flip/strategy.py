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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rbi-ma-cross-bracket-flip"

def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class RbiMaCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma1_period: PositiveInt = 5
    signal_period: PositiveInt = 5
    threshold_long: float = 0.0
    threshold_short: float = 0.0
    stop_loss_pct: PositiveFloat = 0.5
    take_profit_pct: PositiveFloat = 0.2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RbiMaCrossBracketFlip(Strategy):
    """Relative body index MA crossover with percent bracket exits.

    FMZ index 4961 (相对笔涨幅均线交叉策略Relative-Body-Index-Crossover-Strategy.md).
    Executable Pine: ``yn = ema(sum((close-open)/(high-low), MA1), MA1)``;
    ``sig = ema(yn, Signal)``; long on ``crossover(yn, sig)`` with
    ``yn < threshold_long``; short on ``crossover(sig, yn)`` with
    ``yn > threshold_short``. Narrative EMA(13) filter is **not** in Pine.
    Source point SL/TP (300/120) converted to ``stop_loss_pct`` /
    ``take_profit_pct`` (0.5% / 0.2% at ~60k BTC). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-09-26: Strategy Refactor V3. One position sized by the shared
    managed capital-fraction decision against the Runtime exposure snapshot
    (``order_fraction`` 0.3 of initial capital x leverage 1 replaces the
    account-balance ``notional_fraction`` 0.3). The existing close-based stop and
    take profit from the actual average entry are kept; an exit or reversal
    closes reduce-only first and any signal entry opens only once flat with
    nothing pending. A position without an average entry (e.g. after a restart)
    cancels open orders and latches reduce-only closes until flat.
    """

    def __init__(self, config: RbiMaCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        p1 = int(config.ma1_period)
        self._rb: deque[float] = deque(maxlen=p1 + 2)
        self._yn_ema: float | None = None
        self._sig_ema: float | None = None
        self._prev_yn: float | None = None
        self._prev_sig: float | None = None
        self._entry = 0.0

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
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig, yn, sig = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            self._latch_exit()
            return
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None or entry <= 0.0:
                self._latch_exit()
                return
            sl = float(self.config.stop_loss_pct) / 100.0
            tp = float(self.config.take_profit_pct) / 100.0
            if is_long:
                hit = close <= entry * (1.0 - sl) or close >= entry * (1.0 + tp) or short_sig
            else:
                hit = close >= entry * (1.0 + sl) or close <= entry * (1.0 - tp) or long_sig
            if hit and not self._has_pending():
                self._entry = 0.0
                side = OrderSide.BUY if long_sig else OrderSide.SELL if short_sig else None
                if side is not None:
                    self._reverse(side, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        if long_sig:
            self._submit_entry_order(OrderSide.BUY, close)
        elif short_sig:
            self._submit_entry_order(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool):
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        span = h - l
        rb = (c - o) / span if span > 0.0 else 0.0
        self._rb.append(rb)
        p1 = int(self.config.ma1_period)
        p2 = int(self.config.signal_period)
        if len(self._rb) < p1:
            return None
        sum_rb = sum(list(self._rb)[-p1:])
        self._yn_ema = _ema_next(self._yn_ema, sum_rb, p1)
        if self._yn_ema is None:
            return None
        self._sig_ema = _ema_next(self._sig_ema, self._yn_ema, p2)
        if self._sig_ema is None:
            return None
        yn = self._yn_ema
        sig = self._sig_ema
        long_sig = short_sig = False
        if trade and self._prev_yn is not None and self._prev_sig is not None:
            if self._prev_yn <= self._prev_sig and yn > sig and yn < float(self.config.threshold_long):
                long_sig = True
            if self._prev_sig <= self._prev_yn and sig > yn and yn > float(self.config.threshold_short):
                short_sig = True
        self._prev_yn = yn
        self._prev_sig = sig
        if not trade:
            return None
        return long_sig, short_sig, yn, sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _submit_entry_order(self, side: OrderSide, price: float) -> bool:
        """Size one opening order through the managed decision, then submit it."""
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
        self._entry = price
        return True

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite side reduce-only; the new side opens only once flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        """Open a deferred entry only once flat with nothing pending."""
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if (
            self._exit_pending
            or not self.portfolio.is_flat(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._submit_entry_order(side, price)

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rb.clear()
        self._yn_ema = None
        self._sig_ema = None
        self._prev_yn = None
        self._prev_sig = None
        self._entry = 0.0
        self._exit_pending = False
        self._deferred_entry = None
