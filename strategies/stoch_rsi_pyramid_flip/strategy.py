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
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-rsi-pyramid-flip"


class StochRsiPyramidFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 1
    long_threshold: PositiveFloat = 80.0
    short_threshold: PositiveFloat = 20.0
    max_pyramids: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 0.8
    trail_trigger_pct: PositiveFloat = 0.6
    trail_offset_pct: PositiveFloat = 0.6
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.15
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.19


class StochRsiPyramidFlip(Strategy):
    """Stoch RSI K threshold crosses with optional pyramid adds.

    FMZ index 3098 (Momentum-Rotation-Stock-Trading-Strategy.md). Title
    references stock rotation but executable Pine is single-instrument:
  ``goLong`` when K crosses up through 80, ``goShort`` when K crosses down
    through 20, with pyramiding and trail/stop exits. Pine mintick stops map
    to percent equivalents on crypto perps. Source ``period: 5m`` on BTC.

    Changelog 2026-08-13: logic review; ``max_pyramids=1`` collapses Pine leg stops.

    Changelog 2026-09-26: Strategy Refactor V3. Each leg is one managed
    ``order_fraction`` of ``initial_capital x leverage`` (replacing the account-balance
    ``leg_notional_fraction``) sized through the shared capital-fraction decision with the
    Runtime exposure snapshot; same-side adds happen across bars only with nothing
    pending, so the snapshot counts every earlier filled leg, and
    ``order_fraction x max_pyramids`` must fit the envelope. A flip, or a trailing exit
    with a same-bar cross, closes reduce-only first and opens only in
    ``on_position_closed`` once flat with nothing pending. The existing
    ``stop_loss_pct`` now reads the actual average fill (a position without one, e.g.
    after a restart, fails closed), cancels open orders and latches reduce-only closes
    until flat with no entry on that path.
    """

    def __init__(self, config: StochRsiPyramidFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        total = float(config.order_fraction) * int(config.max_pyramids)
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("order_fraction x max_pyramids exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        hist = config.stoch_period + config.smooth_k + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=config.smooth_k)
        self._legs = 0
        self._side: str | None = None
        self._best = 0.0
        self._entry = 0.0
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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_k = self._current_k()
        self._update(bar)
        k = self._current_k()
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        if not in_position and not self._exit_pending and not self._has_pending():
            self._reset_state()
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            self._reset_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if prev_k is None or k is None or self._has_pending():
            return
        cross_long = prev_k < float(self.config.long_threshold) <= k
        cross_short = prev_k > float(self.config.short_threshold) >= k
        if in_position:
            trig = float(self.config.trail_trigger_pct) / 100.0
            off = float(self.config.trail_offset_pct) / 100.0
            entry = self._avg_entry() or self._entry
            if is_long:
                if high >= entry * (1.0 + trig):
                    self._best = max(self._best or high, high)
                trail_hit = self._best > 0.0 and low <= self._best * (1.0 - off)
                flip = cross_short
            else:
                if low <= entry * (1.0 - trig):
                    self._best = min(self._best or low, low)
                trail_hit = self._best > 0.0 and high >= self._best * (1.0 + off)
                flip = cross_long
            if trail_hit or flip:
                self._reset_state()
                # A same-bar cross opens only once the close has filled and the account is flat.
                side = OrderSide.BUY if cross_long else OrderSide.SELL if cross_short else None
                self._deferred_entry = (side, close) if side is not None else None
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if cross_long and self._side != "SHORT":
            self._open_leg(OrderSide.BUY, close)
        elif cross_short and self._side != "LONG":
            self._open_leg(OrderSide.SELL, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open_leg(side, price)

    def _open_leg(self, side: OrderSide, price: float) -> None:
        """Open or add one source-bounded leg; state changes only when an order is submitted."""
        label = "LONG" if side == OrderSide.BUY else "SHORT"
        legs = self._legs if self._side == label else 0
        if legs >= int(self.config.max_pyramids):
            return
        if self._enter(side, price):
            self._side = label
            self._legs = legs + 1
            self._entry = price
            self._best = price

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
        """Percent stop from the actual average fill, scaled by 100 to avoid float misses."""
        entry = self._avg_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update(self, bar: Bar) -> None:
        self.rsi.update_raw(bar.close.as_double())
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            raw = self._raw_stoch()
            if raw is not None:
                self._k_raw.append(raw)

    def _raw_stoch(self) -> float | None:
        period = int(self.config.stoch_period)
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        if hi <= lo:
            return 50.0
        return 100.0 * (window[-1] - lo) / (hi - lo)

    def _current_k(self) -> float | None:
        if len(self._k_raw) < int(self.config.smooth_k):
            return None
        vals = list(self._k_raw)[-int(self.config.smooth_k) :]
        return sum(vals) / len(vals)

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_state(self) -> None:
        self._legs = 0
        self._side = None
        self._best = 0.0
        self._entry = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.rsi.reset()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._reset_state()
