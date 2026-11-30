from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import WeightedMovingAverage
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

STRATEGY_SLUG = "wma-divergence-flip"


class _DivergenceEngine:
    """Pivot-based oscillator divergence detector aligned to Pine ``pivotlow``/``pivothigh``."""

    def __init__(
        self,
        left: int,
        right: int,
        range_lower: int,
        range_upper: int,
        *,
        plot_bull: bool,
        plot_hidden_bull: bool,
        plot_bear: bool,
        plot_hidden_bear: bool,
    ) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._range_lower = range_lower
        self._range_upper = range_upper
        self._plot_bull = plot_bull
        self._plot_hidden_bull = plot_hidden_bull
        self._plot_bear = plot_bear
        self._plot_hidden_bear = plot_hidden_bear
        self._oscs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self._highs: deque[float] = deque(maxlen=self._window)
        self._prev_pl_osc: float | None = None
        self._prev_pl_low: float | None = None
        self._prev_ph_osc: float | None = None
        self._prev_ph_high: float | None = None
        self._bars_since_pl: int | None = None
        self._bars_since_ph: int | None = None

    def update(self, osc: float, low: float, high: float) -> tuple[bool, bool, bool, bool]:
        self._oscs.append(osc)
        self._lows.append(low)
        self._highs.append(high)

        bull = hidden_bull = bear = hidden_bear = False
        if len(self._oscs) < self._window:
            return bull, hidden_bull, bear, hidden_bear

        center = self._left
        oscs = list(self._oscs)
        lows = list(self._lows)
        highs = list(self._highs)

        pl_found = oscs[center] <= min(oscs[:center] + oscs[center + 1 :])
        ph_found = oscs[center] >= max(oscs[:center] + oscs[center + 1 :])

        # Pine ``_inRange(plFound[1])`` uses ``barssince`` excluding the new pivot bar.
        if pl_found:
            pivot_osc = oscs[center]
            pivot_low = lows[center]
            in_range = (
                self._bars_since_pl is not None
                and self._range_lower <= self._bars_since_pl <= self._range_upper
            )
            if self._prev_pl_osc is not None and self._prev_pl_low is not None and in_range:
                osc_hl = pivot_osc > self._prev_pl_osc
                price_ll = pivot_low < self._prev_pl_low
                osc_ll = pivot_osc < self._prev_pl_osc
                price_hl = pivot_low > self._prev_pl_low
                if self._plot_bull and price_ll and osc_hl:
                    bull = True
                if self._plot_hidden_bull and price_hl and osc_ll:
                    hidden_bull = True
            self._prev_pl_osc = pivot_osc
            self._prev_pl_low = pivot_low
            self._bars_since_pl = 0
        elif self._bars_since_pl is not None:
            self._bars_since_pl += 1

        if ph_found:
            pivot_osc = oscs[center]
            pivot_high = highs[center]
            in_range = (
                self._bars_since_ph is not None
                and self._range_lower <= self._bars_since_ph <= self._range_upper
            )
            if self._prev_ph_osc is not None and self._prev_ph_high is not None and in_range:
                osc_lh = pivot_osc < self._prev_ph_osc
                price_hh = pivot_high > self._prev_ph_high
                osc_hh = pivot_osc > self._prev_ph_osc
                price_lh = pivot_high < self._prev_ph_high
                if self._plot_bear and price_hh and osc_lh:
                    bear = True
                if self._plot_hidden_bear and price_lh and osc_hh:
                    hidden_bear = True
            self._prev_ph_osc = pivot_osc
            self._prev_ph_high = pivot_high
            self._bars_since_ph = 0
        elif self._bars_since_ph is not None:
            self._bars_since_ph += 1

        return bull, hidden_bull, bear, hidden_bear

    def reset(self) -> None:
        self._oscs.clear()
        self._lows.clear()
        self._highs.clear()
        self._prev_pl_osc = None
        self._prev_pl_low = None
        self._prev_ph_osc = None
        self._prev_ph_high = None
        self._bars_since_pl = None
        self._bars_since_ph = None


class WmaDivergenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 14
    pivot_left: PositiveInt = 5
    pivot_right: PositiveInt = 5
    range_upper: PositiveInt = 600
    range_lower: PositiveInt = 2
    plot_bull: bool = True
    plot_hidden_bull: bool = True
    plot_bear: bool = True
    plot_hidden_bear: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.41


class WmaDivergenceFlip(Strategy):
    """WMA oscillator pivot divergence long/short flip.

    FMZ index 3564 (基于移动平均线背离策略Moving-Average-Divergence-Strategy.md).
    Pine ``wma(close, len)`` pivot divergences drive ``strategy.entry`` long/short flips;
    plot/alert-only MA level crosses omitted. Bar TF: source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    2026-08-17: Review aligned ``_inRange(plFound[1])`` barssince (count intervening bars,
    not including the new pivot bar) and independent long/short entries so a same-bar
    short covers long.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry to ``on_position_closed`` once flat with nothing
    pending; it never opens while the opposite position is live. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending; a net position without a
    strategy position record (for example after a restart) is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: WmaDivergenceFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._wma = WeightedMovingAverage(int(config.ma_period))
        self._engine = _DivergenceEngine(
            int(config.pivot_left),
            int(config.pivot_right),
            int(config.range_lower),
            int(config.range_upper),
            plot_bull=config.plot_bull,
            plot_hidden_bull=config.plot_hidden_bull,
            plot_bear=config.plot_bear,
            plot_hidden_bear=config.plot_hidden_bear,
        )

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        # Source runs the long entry then the short entry, so a same-bar short covers the
        # long: the net target is short whenever the short signal fires.
        side = OrderSide.SELL if short_sig else OrderSide.BUY
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        self._wma.update_raw(close)
        if not self._wma.initialized:
            return False, False
        bull, hidden_bull, bear, hidden_bear = self._engine.update(
            float(self._wma.value),
            low,
            high,
        )
        if not trade:
            return False, False
        return bull or hidden_bull, bear or hidden_bear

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Added loss exit: completed-bar breach of stop_loss_pct from the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record (e.g. restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._wma.reset()
        self._engine.reset()
        self._exit_pending = False
        self._deferred_entry = None
