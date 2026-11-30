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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-sma-cross-pct-bracket-flip"


class EmaSmaCrossPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 9
    slow_sma_length: PositiveInt = 26
    take_profit_pct: PositiveFloat = 15.0
    stop_loss_pct: PositiveFloat = 20.0
    fill_stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaSmaCrossPctBracketFlip(Strategy):
    """EMA(9)/SMA(26) cross flip with wide percent brackets refreshed each bar.

    FMZ index 3566 (基于移动平均线金叉死叉交易策略Moving-Average-Crossover-Trading-Strategy.md).
    Pine ``ema(9)`` vs ``sma(26)`` crossover/crossunder entries; ``strategy.exit`` profit/loss
    scales from current close (0.15/0.20 inputs). Bar TF: source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    2026-08-17: Review snapshot pending before bracket exits so a reverse-cross flip is not gated.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The source
    brackets are re-anchored on every close, so an added ``fill_stop_loss_pct``
    stop from the actual average fill bounds the loss. Any bracket or fill-stop
    hit cancels orders and latches reduce-only closes until actually flat with
    no working orders (no entry on that bar). A flip closes reduce-only first
    and opens only once flat with no working orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, fill-based
    percent stop, exit latch and close-then-open flips.
    """

    def __init__(self, config: EmaSmaCrossPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_sma_length:
            raise ValueError("fast_ema_length must be less than slow_sma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_pct < 0.1:
            raise ValueError("stop_loss_pct must be >= 0.1")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A flip that could not open before this bar is stale; the new bar decides.
        self._pending_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pending = self._has_pending()

        if (is_long or is_short) and not self._exit_pending:
            self._refresh_brackets(close)
            if self._stop_hit(long=is_long, high=high, low=low) or self._bracket_hit(
                long=is_long, high=high, low=low,
            ):
                self._exit_pending = True
                self._clear_brackets()

        long_sig, short_sig = self._advance(close, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if pending or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
                return
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
                return
            self._enter(OrderSide.SELL, close)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool]:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        long_sig = short_sig = False
        if self._fast.initialized and self._slow.initialized:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            if trade and prev_fast is not None and prev_slow is not None:
                long_sig = prev_fast <= prev_slow and fast_val > slow_val
                short_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return long_sig, short_sig

    def _refresh_brackets(self, close: float) -> None:
        tp_dist = close * float(self.config.take_profit_pct) / 100.0
        sl_dist = close * float(self.config.stop_loss_pct) / 100.0
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._take_profit_price = close + tp_dist
            self._stop_price = close - sl_dist
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._take_profit_price = close - tp_dist
            self._stop_price = close + sl_dist

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0 or self._stop_price <= 0.0:
            return False
        if long:
            return high >= self._take_profit_price or low <= self._stop_price
        return low <= self._take_profit_price or high >= self._stop_price

    def _clear_brackets(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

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

    def _stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self._open_positions()
        # No strategy position record or fill price (e.g. after restart): exit, never hold blind.
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            return True
        pct = float(self.config.fill_stop_loss_pct)
        if long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self) -> None:
        """Cancel orders and keep closing reduce-only until actually flat with no orders."""
        instrument_id = self.config.instrument_id
        self._pending_entry = None
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_orders():
            self._exit_pending = False
            self._clear_brackets()

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        """Open a deferred reversal only once flat with no working orders."""
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_entry = None
        side, price = pending
        self._enter(side, price)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_brackets()
        self._pending_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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
        self._clear_brackets()
        self._exit_pending = False
        self._pending_entry = None
