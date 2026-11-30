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
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "mtf-liquidity-pivot-heatmap-bracket-flip"


class _PivotTracker:
    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[bool, bool]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return False, False
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._left
        pivot_high = highs[center] >= max(highs[:center] + highs[center + 1 :])
        pivot_low = lows[center] <= min(lows[:center] + lows[center + 1 :])
        return pivot_high, pivot_low

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class MtfLiquidityPivotHeatmapBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 7
    pivot_right: PositiveInt = 7
    take_profit_dollar: PositiveFloat = 200.0
    stop_loss_dollar: PositiveFloat = 100.0
    ltf_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    mtf_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    htf_bar_spec: str = "4-HOUR-LAST-EXTERNAL"
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfLiquidityPivotHeatmapBracketFlip(Strategy):
    """MTF pivot low/high entries with dollar brackets from position size.

    2026-08-18 review: arm dollar brackets from planned entry qty, not post-submit position.

    FMZ index 4039 (Multi-Timeframe-Liquidity-Pivot-Heatmap-Strategy.md). Pine
    ``ta.pivothigh`` / ``ta.pivotlow`` on 15m, 1h, and 4h; long on any pivot low,
    short on any pivot high. Take-profit and stop-loss dollar amounts convert to
    price offsets at entry via ``money / (qty * multiplier)``. Source ``period: 4h``
    on ``4-HOUR-LAST-EXTERNAL`` plus 15-MINUTE and 1-HOUR pivot feeds.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (sized once; the dollar bracket
    uses that approved quantity). A reversal closes the open position reduce-only
    first and opens the new side only after ``on_position_closed`` proves the
    account flat with no pending orders. Bracket exits latch: cancel open orders and
    keep closing reduce-only until actually flat. After a restart without bracket
    state the bracket is rebuilt from the average entry and position size.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, restart bracket rebuild and exit latch.
    """

    def __init__(self, config: MtfLiquidityPivotHeatmapBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._bar_types = {
            "ltf": BarType.from_str(f"{config.instrument_id}-{config.ltf_bar_spec}"),
            "mtf": BarType.from_str(f"{config.instrument_id}-{config.mtf_bar_spec}"),
            "htf": BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}"),
        }
        left = int(config.pivot_left)
        right = int(config.pivot_right)
        self._pivots = {key: _PivotTracker(left, right) for key in self._bar_types}
        self._pending_long = False
        self._pending_short = False
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.signal_bar_type, *self._bar_types.values()}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            self._on_feed_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type in self._bar_types.values():
            self._on_feed_bar(bar, trade=False)
        if bar.bar_type != self.signal_bar_type:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_sig, short_sig = self._signal(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if not in_position and not self._has_pending():
            self._clear_brackets()
        exit_hit = in_position and not self._exit_pending and self._stop_hit(high, low, is_long)
        if self._exit_pending or exit_hit:
            self._clear_brackets()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _signal(self, bar: Bar) -> tuple[bool, bool]:
        self._on_feed_bar(bar, trade=False)
        long_sig = self._pending_long
        short_sig = self._pending_short
        self._pending_long = False
        self._pending_short = False
        return long_sig, short_sig

    def _position_quantity(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].quantity) if positions else 0.0

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Dollar bracket; rebuilt from the average entry and position size after a restart."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            avg = self._avg_entry()
            if avg <= 0.0:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._arm_brackets(entry=avg, long=is_long, quantity=self._position_quantity())
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                return True
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _on_feed_bar(self, bar: Bar, *, trade: bool) -> None:
        key = next((k for k, bt in self._bar_types.items() if bt == bar.bar_type), "htf")
        if bar.bar_type == self.signal_bar_type:
            key = "htf"
        tracker = self._pivots.get(key)
        if tracker is None:
            return
        ph, pl = tracker.update(bar.high.as_double(), bar.low.as_double())
        if ph:
            self._pending_short = True
        if pl:
            self._pending_long = True

    def _arm_brackets(self, *, entry: float, long: bool, quantity: float) -> None:
        """Convert the dollar TP/SL to price offsets from the approved entry quantity."""
        if quantity <= 0.0:
            return
        mult = float(self.instrument.multiplier)
        tp_off = float(self.config.take_profit_dollar) / (quantity * mult)
        sl_off = float(self.config.stop_loss_dollar) / (quantity * mult)
        if long:
            self._take_profit_price = entry + tp_off
            self._stop_price = entry - sl_off
        else:
            self._take_profit_price = entry - tp_off
            self._stop_price = entry + sl_off

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
            self._arm_brackets(entry=price, long=side == OrderSide.BUY, quantity=float(quantity))

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in {self.signal_bar_type, *self._bar_types.values()}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        for tracker in self._pivots.values():
            tracker.reset()
        self._pending_long = False
        self._pending_short = False
        self._clear_brackets()
