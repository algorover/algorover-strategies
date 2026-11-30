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


STRATEGY_SLUG = "modelius-volume-zero-cross-flip"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def wilder_atr(
    prev_atr: float | None,
    tr: float,
    length: int,
    sample_count: int,
) -> float:
    if prev_atr is None:
        return tr
    if sample_count <= length:
        return ((prev_atr * (sample_count - 1)) + tr) / sample_count
    return ((prev_atr * (length - 1)) + tr) / length


class ModeliusVolumeZeroCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 14
    oscillating: bool = True
    normalize: bool = False
    trail_activation_pct: PositiveFloat = 0.01
    trail_offset_pct: PositiveFloat = 0.03
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ModeliusVolumeZeroCrossFlip(Strategy):
    """Modelius volume renko oscillator zero-cross flips with optional trail.

    FMZ index 3674 (High-Performance-Algorithmic-Trading-Strategy-Based-on-Quantitative-Models.md).
    Pine ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. Synthetic renko bricks from ATR(14) with
    volume accumulation produce oscillator ``x``; long on ``crossover(x, 0)``, short on
    ``crossunder(x, 0)``. Pine TP/SL default to zero; trailing stop points (10/30) are
    converted to ``trail_activation_pct`` / ``trail_offset_pct`` for crypto perps. SAR/MA
    mentions in the article are narrative-only.
    Review 2026-08-17: honor Pine ``normalize=false`` barcount; trail activates on profit
    pct from entry, not peak*(1-pct).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.30
    account-balance notional fraction). An opposite signal closes reduce-only first and
    opens only in ``on_position_closed`` once flat with nothing pending. The trail only
    arms after a gain, so ``stop_loss_pct`` closes when a completed bar breaches that
    distance from the actual average entry (also after a restart, where the trail entry is
    rebuilt from ``avg_px_open``); a net position without a strategy position record is
    closed. Trail and stop exits latch until flat with nothing pending.
    """

    def __init__(self, config: ModeliusVolumeZeroCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._prev_close_bar: float | None = None
        self._prev_atr: float | None = None
        self._atr_count = 0
        self._currclose: float | None = None
        self._direction = 0
        self._barcount = 1
        self._acc_vol = 0.0
        self._prev_x: float | None = None
        self._trail_peak = 0.0
        self._trail_stop = 0.0
        self._trail_entry = 0.0
        self._trail_active = False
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
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and (
            self._risk_exit_hit(high, low, is_long=is_long)
            or self._trail_hit(close, high, low, is_long=is_long)
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return

        prev_x = state["prev_x"]
        x = state["x"]
        if prev_x is None:
            return

        buy = crossed_over(prev_x, 0.0, x, 0.0)
        sell = crossed_under(prev_x, 0.0, x, 0.0)
        if buy:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._open(OrderSide.BUY, close)
        elif sell:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._open(OrderSide.SELL, close)

    def _trail_hit(self, close: float, high: float, low: float, *, is_long: bool) -> bool:
        """Update the source percent trail; return True when the trail stop is touched."""
        if self._trail_entry <= 0.0:
            # Restart: rebuild the trail basis from the actual average entry.
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if positions:
                self._trail_entry = float(positions[0].avg_px_open)
                self._trail_peak = self._trail_entry
        if is_long:
            self._trail_peak = max(self._trail_peak, close)
            gain_pct = (
                (self._trail_peak - self._trail_entry) / self._trail_entry * 100.0
                if self._trail_entry > 0.0
                else 0.0
            )
            if gain_pct >= float(self.config.trail_activation_pct):
                self._trail_active = True
            if self._trail_active:
                offset = self._trail_peak * (
                    1.0 - float(self.config.trail_offset_pct) / 100.0
                )
                self._trail_stop = max(self._trail_stop, offset)
            return self._trail_stop > 0.0 and low <= self._trail_stop
        self._trail_peak = self._trail_peak or close
        self._trail_peak = min(self._trail_peak, close)
        gain_pct = (
            (self._trail_entry - self._trail_peak) / self._trail_entry * 100.0
            if self._trail_entry > 0.0
            else 0.0
        )
        if gain_pct >= float(self.config.trail_activation_pct):
            self._trail_active = True
        if self._trail_active:
            offset = self._trail_peak * (
                1.0 + float(self.config.trail_offset_pct) / 100.0
            )
            self._trail_stop = (
                offset if self._trail_stop <= 0.0 else min(self._trail_stop, offset)
            )
        return self._trail_stop > 0.0 and high >= self._trail_stop

    def _reset_trail(self) -> None:
        self._trail_peak = self._trail_stop = self._trail_entry = 0.0
        self._trail_active = False

    def _open(self, side: OrderSide, close: float) -> None:
        self._trail_peak = close
        self._trail_stop = 0.0
        self._trail_entry = close
        self._trail_active = False
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close_bar = self._prev_close_bar
        tr = high - low
        if prev_close_bar is not None:
            tr = max(tr, abs(high - prev_close_bar), abs(low - prev_close_bar))
        self._prev_close_bar = close
        self._atr_count += 1
        atr_len = int(self.config.atr_length)
        atr = wilder_atr(self._prev_atr, tr, atr_len, self._atr_count)
        self._prev_atr = atr
        if self._atr_count < atr_len:
            return None

        brick = atr
        prevclose = self._currclose if self._currclose is not None else close
        prevhigh = prevclose + brick
        prevlow = prevclose - brick
        if high > prevhigh:
            self._currclose = high
        elif low < prevlow:
            self._currclose = low
        else:
            self._currclose = prevclose

        prev_direction = self._direction
        if self._currclose > prevclose:
            direction = 1
        elif self._currclose < prevclose:
            direction = -1
        else:
            direction = prev_direction
        direction_changed = direction != prev_direction

        if not direction_changed:
            if self.config.normalize:
                self._barcount += 1
            self._acc_vol += volume
        else:
            self._barcount = 1
            self._acc_vol = volume
        self._direction = direction

        res = (
            self._acc_vol / self._barcount
            if self.config.normalize and self._barcount > 1
            else self._acc_vol
        )
        if self.config.oscillating and direction < 0:
            x = -res
        else:
            x = res

        prev_x = self._prev_x
        self._prev_x = x
        if not trade:
            return None
        return {"x": x, "prev_x": prev_x}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_trail()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self._prev_close_bar = None
        self._prev_atr = None
        self._atr_count = 0
        self._currclose = None
        self._direction = 0
        self._barcount = 1
        self._acc_vol = 0.0
        self._prev_x = None
        self._trail_peak = self._trail_stop = self._trail_entry = 0.0
        self._trail_active = False
        self._exit_pending = False
        self._deferred_entry = None
