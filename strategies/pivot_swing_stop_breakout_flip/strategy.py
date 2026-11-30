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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-swing-stop-breakout-flip"


class _PivotSwingStopState:
    """Pine pivothigh/pivotlow stop entries with pre-touch cancel flags."""

    def __init__(self, left_bars: int, right_bars: int) -> None:
        self._left_bars = left_bars
        self._window = left_bars + right_bars + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._high_price: float | None = None
        self._low_price: float | None = None
        self._long_enabled = False
        self._short_enabled = False

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        tick_size: float,
    ) -> OrderSide | None:
        self._highs.append(high)
        self._lows.append(low)
        new_high_pivot = False
        new_low_pivot = False
        if len(self._highs) == self._window:
            highs = list(self._highs)
            lows = list(self._lows)
            center = self._left_bars
            neighbors_high = highs[:center] + highs[center + 1 :]
            neighbors_low = lows[:center] + lows[center + 1 :]
            if highs[center] > max(neighbors_high):
                self._high_price = highs[center]
                self._long_enabled = True
                new_high_pivot = True
            if lows[center] < min(neighbors_low):
                self._low_price = lows[center]
                self._short_enabled = True
                new_low_pivot = True

        # Pine: swh_cond forces le=true on the confirm bar; cancel only on later bars.
        signal = self._touch_signal(open_price, high, low, tick_size)
        if signal is None:
            if (
                self._long_enabled
                and not new_high_pivot
                and self._high_price is not None
                and high > self._high_price
            ):
                self._long_enabled = False
            if (
                self._short_enabled
                and not new_low_pivot
                and self._low_price is not None
                and low < self._low_price
            ):
                self._short_enabled = False
        return signal

    def _touch_signal(
        self,
        open_price: float,
        high: float,
        low: float,
        tick_size: float,
    ) -> OrderSide | None:
        long_touched = (
            self._long_enabled
            and self._high_price is not None
            and high >= self._high_price + tick_size
        )
        short_touched = (
            self._short_enabled
            and self._low_price is not None
            and low <= self._low_price - tick_size
        )
        if long_touched:
            self._long_enabled = False
        if short_touched:
            self._short_enabled = False
        if long_touched and short_touched:
            assert self._high_price is not None
            assert self._low_price is not None
            high_first = abs(open_price - self._high_price) <= abs(open_price - self._low_price)
            return OrderSide.SELL if high_first else OrderSide.BUY
        if long_touched:
            return OrderSide.BUY
        if short_touched:
            return OrderSide.SELL
        return None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._high_price = None
        self._low_price = None
        self._long_enabled = False
        self._short_enabled = False


class PivotSwingStopBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    left_bars: PositiveInt = 4
    right_bars: PositiveInt = 2
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class PivotSwingStopBreakoutFlip(Strategy):
    """Pivot swing stop breakout long/short flip.

    FMZ index 5151 (简易枢轴反转量化交易策略Simple-Pivot-Reversal-Algorithmic-Trading-Strategy.md).
    Executable Pine arms buy-stop one tick above confirmed ``pivothigh(4,2)`` and sell-stop one
    tick below confirmed ``pivotlow(4,2)``; cancels the arm when price crosses the pivot before
    fill. Source ``period: 2h`` maps to ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-20: initial port.
    Changelog 2026-08-20 review: strict pivothigh/pivotlow; arm survives confirm bar;
    evaluate stop touch after pivot/cancel updates.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending. The source
    has no loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart); a net position without
    a strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotSwingStopBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _PivotSwingStopState(int(config.left_bars), int(config.right_bars))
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
        signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signal is None or self._has_pending():
            return
        close = bar.close.as_double()
        if signal == OrderSide.BUY:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif signal == OrderSide.SELL:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> OrderSide | None:
        assert self.instrument is not None or not trade
        tick_size = self.instrument.price_increment.as_double() if self.instrument else 0.0
        signal = self._state.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            tick_size,
        )
        return signal if trade else None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def _quantity(self, price: float):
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
        self._state.reset()
        self._exit_pending = False
        self._deferred_entry = None
