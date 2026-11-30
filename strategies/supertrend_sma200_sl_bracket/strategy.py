from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "supertrend-sma200-sl-bracket"


class _SmartSupertrend:
    """Pine upLevel/dnLevel SuperTrend from FMZ 3617."""

    def __init__(self, factor: float) -> None:
        self.factor = factor
        self.up_level: float | None = None
        self.dn_level: float | None = None
        self.trend = 1
        self.prev_close: float | None = None

    def update(self, high: float, low: float, close: float, atr: float) -> int:
        hl2 = (high + low) / 2.0
        up = hl2 - self.factor * atr
        dn = hl2 + self.factor * atr
        prior_up = self.up_level if self.up_level is not None else up
        prior_dn = self.dn_level if self.dn_level is not None else dn
        prior_trend = self.trend
        prev_close = close if self.prev_close is None else self.prev_close
        self.up_level = max(up, prior_up) if prev_close > prior_up else up
        self.dn_level = min(dn, prior_dn) if prev_close < prior_dn else dn
        if close > prior_dn:
            self.trend = 1
        elif close < prior_up:
            self.trend = -1
        else:
            self.trend = prior_trend
        self.prev_close = close
        return self.trend

    def reset(self) -> None:
        self.up_level = self.dn_level = self.prev_close = None
        self.trend = 1


class SupertrendSma200SlBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 10
    atr_multiplier: PositiveFloat = 3.0
    sma_length: PositiveInt = 200
    stop_loss_pct: PositiveFloat = 25.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SupertrendSma200SlBracket(Strategy):
    """Smart SuperTrend with SMA200 filter and percent stop loss.

    FMZ index 3617 (Super-Trend-Dual-Moving-Average-Strategy.md). Sticky
    ``trend==1/-1`` entries when close is above/below SMA200; explicit closes
    on opposite trend with SMA filter; ``strategy.exit`` 25% stop approximated
    via bar high/low bracket checks. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` replaces ``notional_fraction``). An opposite
    entry closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The source stop
    is anchored at the entry signal close; after a restart an open position without stop
    state rebuilds it from the actual average entry price (or is closed when there is no
    strategy position record). A stop hit latches (cancel open orders, keep closing
    reduce-only) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, restart
    stop rebuild and exit latch.
    """

    def __init__(self, config: SupertrendSma200SlBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple | None = None
        self.atr = AverageTrueRange(config.atr_length, ma_type=MovingAverageType.WILDER)
        self.sma = SimpleMovingAverage(config.sma_length)
        self._supertrend = _SmartSupertrend(config.atr_multiplier)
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        trend, close, sma = state

        long_entry = trend == 1 and close > sma
        short_entry = trend == -1 and close < sma
        long_close = trend == -1 and close > sma
        short_close = trend == 1 and close < sma

        if (is_long and long_close) or (is_short and short_close):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._stop_price = 0.0
            return

        if long_entry and not is_long:
            self._flip_or_enter(OrderSide.BUY, close, opposite_open=is_short)
        elif short_entry and not is_short:
            self._flip_or_enter(OrderSide.SELL, close, opposite_open=is_long)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the entry signal close; rebuilt from avg_px_open after a restart."""
        sl = float(self.config.stop_loss_pct) / 100.0
        if self._stop_price <= 0.0:
            entry = self._position_avg()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._stop_price = entry * (1.0 - sl) if is_long else entry * (1.0 + sl)
        if is_long:
            return low <= self._stop_price
        return high >= self._stop_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[int, float, float] | None:
        high, low, close = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self.sma.update_raw(close)
        if not self.atr.initialized or not self.sma.initialized:
            return None
        trend = self._supertrend.update(high, low, close, self.atr.value)
        if not trade:
            return None
        return trend, close, float(self.sma.value)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        self._stop_price = price * (1.0 - sl) if side == OrderSide.BUY else price * (1.0 + sl)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _flip_or_enter(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _position_avg(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.atr.reset()
        self.sma.reset()
        self._supertrend.reset()
        self._stop_price = 0.0
