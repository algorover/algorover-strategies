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


STRATEGY_SLUG = "pivot-candle-touch-ce-pe-flip"


def _touches_level_from_below(open_: float, high: float, level: float) -> bool:
    return open_ <= level <= high


def _touches_level_from_above(open_: float, low: float, level: float) -> bool:
    return low <= level <= open_


class _DailyFloorPivots:
    """Classic floor pivots from prior completed daily bar."""

    def __init__(self) -> None:
        self.pp = 0.0
        self.r1 = 0.0
        self.r2 = 0.0
        self.r3 = 0.0
        self.r4 = 0.0
        self.s1 = 0.0
        self.s2 = 0.0
        self.s3 = 0.0
        self.s4 = 0.0
        self.top_cpr = 0.0
        self.bottom_cpr = 0.0
        self.ready = False

    def update(self, daily_high: float, daily_low: float, daily_close: float) -> None:
        pp = (daily_high + daily_low + daily_close) / 3.0
        self.pp = pp
        self.r1 = pp + (pp - daily_low)
        self.s1 = pp - (daily_high - pp)
        self.r2 = pp + (daily_high - daily_low)
        self.s2 = pp - (daily_high - daily_low)
        self.r3 = daily_high + 2.0 * (pp - daily_low)
        self.s3 = daily_low - 2.0 * (daily_high - pp)
        self.r4 = daily_high + 3.0 * (pp - daily_low)
        self.s4 = daily_low - 3.0 * (daily_high - pp)
        bottom_cpr = (daily_high + daily_low) / 2.0
        self.bottom_cpr = bottom_cpr
        self.top_cpr = (pp - bottom_cpr) + pp
        self.ready = True


class _SmaDeque:
    def __init__(self, length: int) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._values.maxlen:
            return None
        self.value = sum(self._values) / len(self._values)
        return self.value


class PivotCandleTouchCePeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    min_body_pct: PositiveFloat = 0.000283
    mvwap_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotCandleTouchCePeFlip(Strategy):
    """Contrarian pivot-touch entries on qualifying candle patterns.

    FMZ index 4164 (Multi-Dimensional-Pivot-Point-Trading-System-with-Dynamic-
    Fibonacci-Indicators.md). Pine ``redTouchPivot`` opens CE long; ``greenTouchPivot``
    opens PE short at daily pivots, CPR, VWAP or MVWAP. RSI/SMA/EMA plots omitted.
    Source narrative ``3m``; FMZ backtest ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    ``min_body_pct`` replaces Pine fixed 17-point body at BTC scale.
    VWAP uses ``close`` per Pine ``ta.vwap(close)``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so ``stop_loss_pct`` from the actual
    average fill (``avg_px_open``) is checked on every completed signal bar; it cancels
    open orders and closes reduce-only, latching until flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: PivotCandleTouchCePeFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(f"{config.instrument_id}-{config.daily_bar_spec}")
        self._pivots = _DailyFloorPivots()
        self._vwap = 0.0
        self._vwap_ready = False
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._mvwap = _SmaDeque(int(config.mvwap_length))

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in {self.signal_bar_type, self.daily_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._pivots.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._pivots.update(bar.high.as_double(), bar.low.as_double(), bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float) -> None:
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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        if not self._pivots.ready:
            return None
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._cum_pv += close * volume
        self._cum_vol += volume
        if self._cum_vol > 0.0:
            self._vwap = self._cum_pv / self._cum_vol
            self._vwap_ready = True
        mvwap_val = self._mvwap.update(self._vwap) if self._vwap_ready else None
        if not self._vwap_ready or mvwap_val is None:
            return None

        candle_range = high - low
        min_body = close * float(self.config.min_body_pct)
        green = (
            close > open_
            and candle_range >= min_body
            and open_ < (low + 0.382 * candle_range)
            and close > (low + 0.682 * candle_range)
        )
        red = close < open_ and candle_range >= min_body

        pivot_levels = (
            self._pivots.pp,
            self._pivots.r1,
            self._pivots.r2,
            self._pivots.r3,
            self._pivots.r4,
            self._pivots.s1,
            self._pivots.s2,
            self._pivots.s3,
            self._pivots.s4,
        )
        vwap_levels = (self._vwap, mvwap_val)
        green_touch = green and (
            any(_touches_level_from_below(open_, high, level) for level in pivot_levels)
            or any(_touches_level_from_below(open_, high, level) for level in vwap_levels)
        )
        red_touch = red and (
            any(_touches_level_from_above(open_, low, level) for level in pivot_levels)
            or any(_touches_level_from_above(open_, low, level) for level in vwap_levels)
        )
        if not trade:
            return False, False
        return red_touch, green_touch

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
        self.unsubscribe_bars(self.daily_bar_type)

    def on_reset(self) -> None:
        self._pivots = _DailyFloorPivots()
        self._vwap = 0.0
        self._vwap_ready = False
        self._cum_pv = 0.0
        self._cum_vol = 0.0
        self._mvwap = _SmaDeque(int(self.config.mvwap_length))
        self._exit_pending = False
        self._deferred_entry = None
