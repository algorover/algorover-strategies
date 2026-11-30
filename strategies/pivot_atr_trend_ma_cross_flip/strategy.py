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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "pivot-atr-trend-ma-cross-flip"


class _AtrTrailTrend:
    """Pine ATR trailing trend (Factor/Pd) from FMZ 4129."""

    def __init__(self, factor: float) -> None:
        self._factor = factor
        self.trend = 1
        self._trend_up = 0.0
        self._trend_down = 0.0
        self._prev_close: float | None = None
        self._prev_trend_up = 0.0
        self._prev_trend_down = 0.0
        self._ready = False

    def update(self, high: float, low: float, close: float, atr: float) -> float | None:
        hl2 = (high + low) / 2.0
        up = hl2 - self._factor * atr
        dn = hl2 + self._factor * atr
        if not self._ready:
            self._trend_up = up
            self._trend_down = dn
            self._prev_trend_up = up
            self._prev_trend_down = dn
            self._prev_close = close
            self._ready = True
            return self._trend_up if self.trend == 1 else self._trend_down

        prev_close = self._prev_close if self._prev_close is not None else close
        trend_up = max(up, self._prev_trend_up) if prev_close > self._prev_trend_up else up
        trend_down = min(dn, self._prev_trend_down) if prev_close < self._prev_trend_down else dn
        if close > self._prev_trend_down:
            self.trend = 1
        elif close < self._prev_trend_up:
            self.trend = -1
        tsl = trend_up if self.trend == 1 else trend_down
        self._trend_up = trend_up
        self._trend_down = trend_down
        self._prev_trend_up = trend_up
        self._prev_trend_down = trend_down
        self._prev_close = close
        return tsl

    @property
    def initialized(self) -> bool:
        return self._ready

    def reset(self) -> None:
        self.trend = 1
        self._trend_up = 0.0
        self._trend_down = 0.0
        self._prev_close = None
        self._prev_trend_up = 0.0
        self._prev_trend_down = 0.0
        self._ready = False


class PivotAtrTrendMaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    daily_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ma_length: PositiveInt = 20
    atr_factor: PositiveFloat = 2.0
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotAtrTrendMaCrossFlip(Strategy):
    """Daily pivot cross with ATR trail exit and SMA filter.

    FMZ index 4129 (多空指标策略Dual-Thrust-Indicator-Strategy.md). Executable Pine
    enters long when bullish bar crosses daily PP up with close above SMA(20); short when
    bearish bar crosses PP down with close below SMA(20). Closes long when open < Tsl and
    short when open > Tsl (ATR trailing bands, Factor=2, Pd=10). Daily pivots from prior
    session HLC. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The ATR trail exit is not anchored to the fill, so a
    ``stop_loss_pct`` loss exit from the actual average fill (``avg_px_open``) is checked
    on every completed signal bar; it and the trail exit cancel open orders and close
    reduce-only, latching until flat with nothing pending. A net position without a
    strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: PivotAtrTrendMaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.daily_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.daily_bar_spec}",
        )
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._trail = _AtrTrailTrend(float(config.atr_factor))
        self._daily_high: float | None = None
        self._daily_low: float | None = None
        self._daily_close: float | None = None
        self._pp: float | None = None
        self._tsl: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.daily_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.daily_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.daily_bar_type:
            self._advance_daily(data)
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.daily_bar_type:
            self._advance_daily(bar)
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
        long_sig, short_sig, close_long, close_short = signals or (False, False, False, False)
        exit_now = in_position and not self._exit_pending and (
            (is_long and close_long)
            or (is_short and close_short)
            or self._stop_hit(bar.high.as_double(), bar.low.as_double(), is_long=is_long)
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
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

    def _advance_daily(self, bar: Bar) -> None:
        self._daily_high = bar.high.as_double()
        self._daily_low = bar.low.as_double()
        self._daily_close = bar.close.as_double()
        if (
            self._daily_high is not None
            and self._daily_low is not None
            and self._daily_close is not None
        ):
            self._pp = (self._daily_high + self._daily_low + self._daily_close) / 3.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        if self._pp is None:
            return None
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        pp = float(self._pp)
        self._ma.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not self._ma.initialized or not self._atr.initialized:
            return None
        tsl = self._trail.update(high, low, close, float(self._atr.value))
        if tsl is None:
            return None
        self._tsl = tsl
        ma = float(self._ma.value)
        bullish = close > open_px
        bearish = close < open_px
        long_sig = bullish and open_px < pp and close > pp and close > ma
        short_sig = bearish and open_px > pp and close < pp and close < ma
        close_long = open_px < tsl
        close_short = open_px > tsl
        if not trade:
            return None
        return long_sig, short_sig, close_long, close_short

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
        self._ma.reset()
        self._atr.reset()
        self._trail.reset()
        self._daily_high = None
        self._daily_low = None
        self._daily_close = None
        self._pp = None
        self._tsl = None
        self._exit_pending = False
        self._deferred_entry = None
