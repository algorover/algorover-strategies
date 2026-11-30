from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ict-order-block-fair-value"


def stop_breached(side: int, average_entry: float | None, high: float, low: float,
                  stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill, compared scaled by 100.

    An open position without a known average entry fails closed.
    """
    if side == 0:
        return False
    if average_entry is None or average_entry <= 0.0:
        return True
    if side == 1:
        return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)
    return high * 100.0 >= average_entry * (100.0 + stop_loss_pct)


class IctOrderBlockFairValueConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    block_length: PositiveInt = 20
    fair_value_period: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.4


class IctOrderBlockFairValue(Strategy):
    """ICT-style order block near SMA fair value.

    FMZ index 3028 (基于价格行为的机构交易策略Institutional-Trader-Strategy-Based-on-Price-Action.md).
    Order block when ``(close - fairValue) <= 0.382 * (highest - lowest)`` over
    ``block_length``; buy when close above fair value SMA, sell when below.
    Source ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``.
    Managed runtime (Strategy Refactor V3): each opening order targets
    ``initial_capital * leverage * order_fraction`` through the shared
    ``capital_fraction_decision`` with the Runtime exposure snapshot. Reversals
    close reduce-only first and open the new side only once flat with nothing
    pending. A ``stop_loss_pct`` stop from the actual average fill, checked on
    completed bars, latches a reduce-only exit until flat.

    Changelog 2026-08-13: drop ``abs()`` on fair-value diff — Pine tests one-sided
    ``close - fairValue``, not symmetric distance.
    """

    def __init__(self, config: IctOrderBlockFairValueConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        bl = int(config.block_length)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fair_value = SimpleMovingAverage(int(config.fair_value_period))
        self._highs: deque[float] = deque(maxlen=bl)
        self._lows: deque[float] = deque(maxlen=bl)
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_block, sell_block = self._advance(bar)
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Risk exit runs before signal readiness and pending-order checks.
        if self._exit_pending or stop_breached(
            side, self._average_entry(), bar.high.as_double(), bar.low.as_double(),
            float(self.config.stop_loss_pct),
        ):
            self._latch_risk_exit(side)
            return
        if side != 0:
            self._pending_reversal = 0
        if self._has_pending() or (not buy_block and not sell_block):
            return

        target = 0
        if buy_block and side != 1:
            target = 1
        elif sell_block and side != -1:
            target = -1
        if target == 0:
            return
        if side != 0:
            # Close-then-open reversal: the new side is sized only once flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)

    def _latch_risk_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, self._last_close)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fair_value.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)

        bl = int(self.config.block_length)
        if not self._fair_value.initialized or len(self._highs) < bl:
            return False, False

        highest = max(self._highs)
        lowest = min(self._lows)
        spread = highest - lowest
        fair = float(self._fair_value.value)
        diff = close - fair
        is_block = diff <= 0.382 * spread
        buy_block = is_block and close > fair
        sell_block = is_block and close < fair
        return buy_block, sell_block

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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fair_value.reset()
        self._highs.clear()
        self._lows.clear()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
