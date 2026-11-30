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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "evwma-sticky-pct-stop-flip"


class EvwmaStickyPctStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sum_length: PositiveInt = 5
    slow_sum_length: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 0.09
    use_atr_stop: bool = False
    atr_stop_period: PositiveInt = 20
    atr_stop_multiplier: PositiveFloat = 1.5
    use_longs: bool = True
    use_shorts: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class EvwmaStickyPctStopFlip(Strategy):
    """EVWMA sticky stance with fixed or ATR stop.

    FMZ index 3669 (Quantitative-Moving-Average-Trend-Following-Strategy.md).
    Volume-weighted moving averages (fast/slow) define sticky long/short stance;
    ``strategy.entry`` on each bar while stance holds; fixed-percent or ATR stop
    on close touch. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The fixed-percent stop (``stop_loss_pct``, a fraction) is
    measured from the actual average entry price on every completed bar; the optional ATR
    stop level is set on the flip bar and falls back to the percent stop when no level is
    recorded (for example after a restart). Stops cancel open orders and close reduce-only
    through a latch until flat. An opposite stance closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stops from the actual average entry and exit latch.
    """

    def __init__(self, config: EvwmaStickyPctStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._volumes: deque[float] = deque(maxlen=max(int(config.fast_sum_length), int(config.slow_sum_length)))
        self._fast_evwma: float | None = None
        self._slow_evwma: float | None = None
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._atr = AverageTrueRange(int(config.atr_stop_period))
        self._long_stop: float | None = None
        self._short_stop: float | None = None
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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # Stop levels belong to the side actually held; stale levels never carry over.
        if not is_long:
            self._long_stop = None
        if not is_short:
            self._short_stop = None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        if self.config.use_atr_stop:
            atr_val = state.get("atr")
            if state["long_flip"] and atr_val is not None:
                self._long_stop = close - atr_val * float(self.config.atr_stop_multiplier)
            if state["short_flip"] and atr_val is not None:
                self._short_stop = close + atr_val * float(self.config.atr_stop_multiplier)

        long_stance = state["long"]
        short_stance = state["short"]
        if self.config.use_longs and long_stance:
            if is_long:
                return
            side = OrderSide.BUY
        elif self.config.use_shorts and short_stance:
            if is_short:
                return
            side = OrderSide.SELL
        elif (not self.config.use_shorts and short_stance and is_long) or (
            not self.config.use_longs and long_stance and is_short
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            return
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        volume = bar.volume.as_double()
        close = bar.close.as_double()
        self._volumes.append(volume)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        fast_len = int(self.config.fast_sum_length)
        slow_len = int(self.config.slow_sum_length)
        if len(self._volumes) < slow_len:
            return None
        vols = list(self._volumes)
        fast_vol_period = sum(vols[-fast_len:])
        slow_vol_period = sum(vols[-slow_len:])
        if fast_vol_period <= 0.0 or slow_vol_period <= 0.0:
            return None
        prev_fast = self._fast_evwma if self._fast_evwma is not None else close
        prev_slow = self._slow_evwma if self._slow_evwma is not None else close
        fast_evwma = ((fast_vol_period - volume) * prev_fast + volume * close) / fast_vol_period
        slow_evwma = ((slow_vol_period - volume) * prev_slow + volume * close) / slow_vol_period
        self._prev_fast = self._fast_evwma
        self._prev_slow = self._slow_evwma
        self._fast_evwma = fast_evwma
        self._slow_evwma = slow_evwma
        long_stance = fast_evwma > slow_evwma
        short_stance = fast_evwma < slow_evwma
        long_flip = False
        short_flip = False
        if self._prev_fast is not None and self._prev_slow is not None:
            long_flip = _crossed_over(self._prev_fast, self._prev_slow, fast_evwma, slow_evwma)
            short_flip = _crossed_under(self._prev_fast, self._prev_slow, fast_evwma, slow_evwma)
        if not trade:
            return None
        atr_val = float(self._atr.value) if self._atr.initialized else None
        return {
            "long": long_stance,
            "short": short_stance,
            "long_flip": long_flip,
            "short_flip": short_flip,
            "atr": atr_val,
        }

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        level = self._long_stop if is_long else self._short_stop
        if self.config.use_atr_stop and level is not None:
            return low <= level if is_long else high >= level
        # Percent stop (stop_loss_pct is a fraction), also the fallback when no ATR level is
        # recorded; compared in percent scaled by 100 so an exact touch is not lost.
        pct = float(self.config.stop_loss_pct) * 100.0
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
        self._volumes.clear()
        self._fast_evwma = None
        self._slow_evwma = None
        self._prev_fast = None
        self._prev_slow = None
        self._atr.reset()
        self._long_stop = None
        self._short_stop = None
        self._exit_pending = False
        self._deferred_entry = None
