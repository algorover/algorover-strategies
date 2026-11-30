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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-ema-volume-breakout-flip"


class _BarsSince:
    def __init__(self) -> None:
        self._count: int | None = None

    def update(self, condition: bool) -> int | None:
        if condition:
            self._count = 0
        elif self._count is not None:
            self._count += 1
        return self._count

    def reset(self) -> None:
        self._count = None


class MultiEmaVolumeBreakoutFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    breakout_candles: PositiveInt = 20
    range_candles: PositiveInt = 10
    ema_long_period: PositiveInt = 200
    ema_medium_period: PositiveInt = 50
    ema_short_period: PositiveInt = 30
    consolidation_bars: PositiveInt = 10
    narrow_atr_mult: PositiveFloat = 0.5
    atr_length: PositiveInt = 14
    breakout_confirm_bars: PositiveInt = 3
    volume_mult: PositiveFloat = 2.0
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiEmaVolumeBreakoutFlip(Strategy):
    """EMA-stack volume breakout with consolidation short and EMA200 exit.

    FMZ index 4334 (Multi-Trend-Breakout-Momentum-Trading-Strategy.md).
    Long on recent high breakout with 2x volume, EMA30>50>200 stack, and close
    above prior range high; short on mirrored breakout or narrow consolidation
    below EMA50. Exits when close crosses the 200 EMA. Source ``period: 1d``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries open only when flat
    and an exit bar never re-enters. The EMA200 exit is not anchored to the entry, so a
    ``stop_loss_pct`` stop from the actual average fill (``avg_px_open``) is checked on
    every completed bar; it cancels open orders and closes reduce-only, latching until
    flat with nothing pending. A net position without a strategy position record is
    closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: MultiEmaVolumeBreakoutFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        bl = int(config.breakout_candles)
        rc = int(config.range_candles)
        cb = int(config.consolidation_bars)
        self._highs_breakout: deque[float] = deque(maxlen=bl + 1)
        self._lows_breakout: deque[float] = deque(maxlen=bl + 1)
        self._highs_range: deque[float] = deque(maxlen=rc + 1)
        self._lows_range: deque[float] = deque(maxlen=rc + 1)
        self._cons_highs: deque[float] = deque(maxlen=cb)
        self._cons_lows: deque[float] = deque(maxlen=cb)
        self._cons_spread: deque[float] = deque(maxlen=cb)
        self._volume_ma = SimpleMovingAverage(bl)
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_period))
        self._ema_medium = ExponentialMovingAverage(int(config.ema_medium_period))
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_period))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._bars_since_up = _BarsSince()
        self._bars_since_down = _BarsSince()
        self._prev_ema_long: float | None = None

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
        if self._has_pending():
            return
        state = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return
        close = bar.close.as_double()
        if is_long and state["exit_long"]:
            self.close_all_positions(iid, reduce_only=True)
            return
        if is_short and state["exit_short"]:
            self.close_all_positions(iid, reduce_only=True)
            return
        if is_long or is_short:
            return
        if state["long"]:
            self._enter(OrderSide.BUY, close)
        elif state["short"] and self.config.allow_short:
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        bl = int(self.config.breakout_candles)
        rc = int(self.config.range_candles)
        cb = int(self.config.consolidation_bars)

        prev_highest = max(list(self._highs_breakout)[:-1]) if len(self._highs_breakout) >= bl + 1 else None
        prev_lowest = min(list(self._lows_breakout)[:-1]) if len(self._lows_breakout) >= bl + 1 else None
        prev_range_high = max(list(self._highs_range)[:-1]) if len(self._highs_range) >= rc + 1 else None
        prev_range_low = min(list(self._lows_range)[:-1]) if len(self._lows_range) >= rc + 1 else None

        self._highs_breakout.append(high)
        self._lows_breakout.append(low)
        self._highs_range.append(high)
        self._lows_range.append(low)
        self._volume_ma.update_raw(volume)
        self._ema_long.update_raw(close)
        self._ema_medium.update_raw(close)
        self._ema_short.update_raw(close)
        self._atr.update_raw(high, low, close)

        if not (
            prev_highest is not None
            and prev_lowest is not None
            and prev_range_high is not None
            and prev_range_low is not None
            and self._volume_ma.initialized
            and self._ema_long.initialized
            and self._ema_medium.initialized
            and self._ema_short.initialized
            and self._atr.initialized
        ):
            return None

        breakout_up = close > prev_highest
        breakout_down = close < prev_lowest
        bars_since_up = self._bars_since_up.update(breakout_up)
        bars_since_down = self._bars_since_down.update(breakout_down)
        volume_ok = volume > float(self.config.volume_mult) * float(self._volume_ma.value)
        ema_long = float(self._ema_long.value)
        ema_medium = float(self._ema_medium.value)
        ema_short = float(self._ema_short.value)
        ema_long_slope_down = (
            self._prev_ema_long is not None and ema_long < self._prev_ema_long
        )
        self._prev_ema_long = ema_long

        self._cons_highs.append(high)
        self._cons_lows.append(low)
        self._cons_spread.append(high - ema_medium)
        narrow = False
        all_below_medium = False
        if len(self._cons_highs) >= cb:
            range_high = max(self._cons_highs)
            range_low = min(self._cons_lows)
            range_size = range_high - range_low
            narrow = range_size < float(self.config.narrow_atr_mult) * float(self._atr.value)
            all_below_medium = max(self._cons_spread) < 0.0

        confirm = int(self.config.breakout_confirm_bars)
        long_cond = (
            bars_since_up is not None
            and bars_since_up <= confirm
            and volume_ok
            and close > prev_range_high
            and close > ema_long
            and ema_short > ema_medium > ema_long
        )
        short_breakout = (
            bars_since_down is not None
            and bars_since_down <= confirm
            and volume_ok
            and close < prev_range_low
            and close < ema_long
            and ema_short < ema_medium < ema_long
            and ema_long_slope_down
        )
        short_consolidation = narrow and all_below_medium
        short_cond = (short_breakout or short_consolidation) and self.config.allow_short

        if not trade:
            return {
                "long": long_cond,
                "short": short_cond,
                "exit_long": close < ema_long,
                "exit_short": close > ema_long,
            }

        return {
            "long": long_cond,
            "short": short_cond,
            "exit_long": close < ema_long,
            "exit_short": close > ema_long,
        }

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs_breakout.clear()
        self._lows_breakout.clear()
        self._highs_range.clear()
        self._lows_range.clear()
        self._cons_highs.clear()
        self._cons_lows.clear()
        self._cons_spread.clear()
        self._volume_ma.reset()
        self._ema_long.reset()
        self._ema_medium.reset()
        self._ema_short.reset()
        self._atr.reset()
        self._bars_since_up.reset()
        self._bars_since_down.reset()
        self._prev_ema_long = None
        self._exit_pending = False
