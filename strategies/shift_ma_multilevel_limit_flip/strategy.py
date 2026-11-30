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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide, TimeInForce
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "shift-ma-multilevel-limit-flip"
MAX_LEVELS = 3


def stop_loss_hit(side: int, avg_entry: float | None, high: float, low: float, pct: float) -> bool:
    """Percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if side == 0:
        return False
    if avg_entry is None or avg_entry <= 0.0:
        return True
    if side > 0:
        return low * 100.0 <= avg_entry * (100.0 - pct)
    return high * 100.0 >= avg_entry * (100.0 + pct)


def shifted_line(ma: float, level_pct: float, tick: float = 0.01) -> float:
    raw = ma * (1.0 + level_pct / 100.0)
    if tick <= 0:
        return raw
    return round(raw / tick) * tick


class ShiftMaMultilevelLimitFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 3
    long_lines: PositiveInt = 3
    short_lines: PositiveInt = 3
    short_level1_pct: PositiveFloat = 5.0
    short_level2_pct: PositiveFloat = 10.0
    short_level3_pct: PositiveFloat = 15.0
    long_level1_pct: float = -5.0
    long_level2_pct: float = -10.0
    long_level3_pct: float = -15.0
    stop_loss_pct: PositiveFloat = 20.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ShiftMaMultilevelLimitFlip(Strategy):
    """Noro ShiftMA-multi limit pyramid with baseline MA exit.

    FMZ index 4143 (Multi-level-Shift-Moving-Average-Trading-Strategy.md).
    OHLC4 SMA limit entries at three shifted long/short lines; close at baseline MA.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
  2026-08-18: limit fills when bar range touches limit price (bar-only).

    Changelog 2026-09-26: Strategy Refactor V3. The former ``notional_fraction`` of
    account balance is a managed ``order_fraction`` of ``initial_capital x leverage``
    per level leg, sized through the shared capital-fraction decision with the Runtime
    exposure snapshot (one leg per bar). The source has three levels per side, so
    ``order_fraction x 3`` must fit the exposure envelope. A bar that submits a long
    leg no longer also submits an opposite short leg. Added ``stop_loss_pct`` loss exit
    from the actual average fill on completed bars; it (or a position without an average
    entry, e.g. after a restart) cancels open orders, resets the level count and latches
    reduce-only closes until flat, with no entry on that path.
    """

    def __init__(self, config: ShiftMaMultilevelLimitFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_LEVELS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 3 levels exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._fills_at_level = 0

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
        ma = self._advance(bar, trade=True)
        side = self._current_side()
        if self._exit_pending or (side != 0 and self._stop_required(side, bar)):
            if self._latch_exit(side != 0):
                return
        if ma is None or self._has_pending():
            return

        tick = float(self.instrument.price_increment)
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and low <= ma:
            self.close_all_positions(trade_id, reduce_only=True)
            self._fills_at_level = 0
            return
        if is_short and high >= ma:
            self.close_all_positions(trade_id, reduce_only=True)
            self._fills_at_level = 0
            return

        long_levels = [
            shifted_line(ma, float(self.config.long_level1_pct), tick),
            shifted_line(ma, float(self.config.long_level2_pct), tick),
            shifted_line(ma, float(self.config.long_level3_pct), tick),
        ]
        short_levels = [
            shifted_line(ma, float(self.config.short_level1_pct), tick),
            shifted_line(ma, float(self.config.short_level2_pct), tick),
            shifted_line(ma, float(self.config.short_level3_pct), tick),
        ]

        lots = self._fills_at_level
        long_submitted = False
        if not is_short:
            if lots == 0 and int(self.config.long_lines) >= 1 and low <= long_levels[0] <= high:
                long_submitted = self._enter(OrderSide.BUY, long_levels[0])
                lots = 1
            elif lots <= 1 and int(self.config.long_lines) >= 2 and low <= long_levels[1] <= high:
                long_submitted = self._enter(OrderSide.BUY, long_levels[1])
                lots = 2
            elif lots <= 2 and int(self.config.long_lines) >= 3 and low <= long_levels[2] <= high:
                long_submitted = self._enter(OrderSide.BUY, long_levels[2])
                lots = 3

        if not is_long and not long_submitted:
            if lots == 0 and int(self.config.short_lines) >= 1 and low <= short_levels[0] <= high:
                self._enter(OrderSide.SELL, short_levels[0])
                lots = -1
            elif lots >= -1 and int(self.config.short_lines) >= 2 and low <= short_levels[1] <= high:
                self._enter(OrderSide.SELL, short_levels[1])
                lots = -2
            elif lots >= -2 and int(self.config.short_lines) >= 3 and low <= short_levels[2] <= high:
                self._enter(OrderSide.SELL, short_levels[2])
                lots = -3

        self._fills_at_level = lots

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        ohlc4 = (
            bar.open.as_double()
            + bar.high.as_double()
            + bar.low.as_double()
            + bar.close.as_double()
        ) / 4.0
        self._sma.update_raw(ohlc4)
        if not self._sma.initialized:
            return None
        value = float(self._sma.value)
        if not trade:
            return None
        return value

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _stop_required(self, side: int, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(
            side, avg, bar.high.as_double(), bar.low.as_double(), float(self.config.stop_loss_pct),
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._fills_at_level = 0
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot; never assume flat exposure."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fills_at_level = 0
        self._exit_pending = False
