from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trend-catcher-frs-ma-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class TrendCatcherFrsMaBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    range_length: PositiveInt = 10
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 2.5
    ma_length: PositiveInt = 5
    frs_limit: PositiveFloat = 50.0
    exit_qty_percent: PositiveFloat = 50.0
    fill_stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class TrendCatcherFrsMaBracketFlip(Strategy):
    """Range-efficiency limit crossover with MA slope filter and partial bracket.

    FMZ index 5386 (Trend-Catcher-Strategy.md). Pine ``frs`` crosses above 50
    with rising/falling SMA(5) for entries; ``strategy.exit`` closes 50% at
    percent TP/SL; MA slope change closes remainder. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. 2026-08-21: entry signals flip net
    position instead of requiring flat.

    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    The source 50% TP/SL levels are measured from the actual average fill. The source SL
    closes only half, so ``fill_stop_loss_pct`` (not in the source) closes the whole
    position from the actual average fill with a reduce-only latch.
    """

    def __init__(self, config: TrendCatcherFrsMaBracketFlipConfig) -> None:
        super().__init__(config)
        if config.exit_qty_percent > 100.0:
            raise ValueError("exit_qty_percent must be <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        length = int(config.range_length)
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._ranges: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=int(config.ma_length))
        self._prev_ma: float | None = None
        self._prev_frs: float | None = None
        self._partial_done = False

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        result = self._advance(bar, trade=True)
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
            is_long = is_short = False
        if result is None or self._has_pending():
            return
        long_entry, short_entry, close_long, close_short = result
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if (is_long or is_short) and not self._partial_done:
            if self._partial_hit(high, low, is_long=is_long):
                self._partial_close(is_long=is_long)
        closing = False
        if close_long and is_long:
            closing = True
            is_long = False
        if close_short and is_short:
            closing = True
            is_short = False
        side = None
        if long_entry and not is_long:
            closing = closing or is_short
            side = OrderSide.BUY
        elif short_entry and not is_short:
            closing = closing or is_long
            side = OrderSide.SELL
        if closing:
            # Close first; any new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close) if side is not None else None
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ranges.append(high - low)
        length = int(self.config.range_length)
        if len(self._highs) < length:
            return None
        range_sum = sum(self._ranges)
        if range_sum <= 0.0:
            frs = 0.0
        else:
            frs = 100.0 * (max(self._highs) - min(self._lows)) / range_sum
        self._closes.append(close)
        if len(self._closes) < int(self.config.ma_length):
            self._prev_frs = frs
            return None
        ma = sum(self._closes) / len(self._closes)
        prev_ma = self._prev_ma if self._prev_ma is not None else ma
        limit = float(self.config.frs_limit)
        crossed = self._prev_frs is not None and _crossed_over(self._prev_frs, limit, frs, limit)
        ma_rising = ma > prev_ma
        ma_falling = ma < prev_ma
        self._prev_ma = ma
        long_entry = crossed and ma_rising
        short_entry = crossed and ma_falling
        close_long = ma_falling
        close_short = ma_rising
        self._prev_frs = frs
        if not trade:
            return None
        return long_entry, short_entry, close_long, close_short

    def _partial_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source 50% TP/SL levels measured from the actual average fill (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return False
        entry = float(positions[0].avg_px_open)
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return high * 100.0 >= entry * (100.0 + tp) or low * 100.0 <= entry * (100.0 - sl)
        return low * 100.0 <= entry * (100.0 - tp) or high * 100.0 >= entry * (100.0 + sl)

    def _partial_close(self, *, is_long: bool) -> None:
        assert self.instrument is not None
        position = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not position:
            return
        qty = position[0].quantity.as_double()
        raw = qty * float(self.config.exit_qty_percent) / 100.0
        try:
            close_qty = self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return
        if close_qty.as_double() <= 0.0:
            return
        side = OrderSide.SELL if is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=close_qty,
                reduce_only=True,
            ),
        )
        self._partial_done = True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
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
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Clear per-position state once the position is closed."""
        self._partial_done = False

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
        pct = float(self.config.fill_stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._highs.clear()
        self._lows.clear()
        self._ranges.clear()
        self._closes.clear()
        self._prev_ma = None
        self._prev_frs = None
        self._partial_done = False
