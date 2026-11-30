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


STRATEGY_SLUG = "noro-trend-ma-extreme-flip"


def ohlc4(open_: float, high: float, low: float, close: float) -> float:
    return (open_ + high + low + close) / 4.0


def bar_color(open_: float, close: float) -> int:
    if close > open_:
        return 1
    if close < open_:
        return -1
    return 0


def color_bars_match(bars_q: int, current: int, prev1: int, prev2: int, *, bullish: bool) -> bool:
    target = 1 if bullish else -1
    if bars_q == 0:
        return True
    if bars_q == 1:
        return current == target
    if bars_q == 2:
        return current == target and prev1 == target
    if bars_q >= 3:
        return current == target and prev1 == target and prev2 == target
    return False


class NoroTrendMaExtremeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    use_ohlc4: bool = False
    use_fast_ma_filter: bool = True
    fast_length: PositiveInt = 5
    slow_length: PositiveInt = 21
    bars_q: PositiveInt = 2
    need_extreme: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NoroTrendMaExtremeFlip(Strategy):
    """Noro Trend MAs v1.9 extreme dual-channel event flip.

    FMZ index 4776 (极端的Noro趋势均线策略Extreme-version-of-Noros-Trend-Moving-Averages-Strategy.md).
    Executable Pine: slow/fast price-channel centers, recursive trend, candle-color filter,
  ``up``/``dn`` entries plus ``up2`` extreme long when ``needex``; ``dn2`` is always zero in source.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Percent-equity sizing is replaced by managed sizing (below).
    Optional ``needstops`` left disabled (Pine default false).

    Changelog 2026-08-20: initial port; extreme long leg only (``dn2`` inert in Pine).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). An opposite signal closes reduce-only first and opens only
    in ``on_position_closed`` once flat with nothing pending. The source has no loss
    exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NoroTrendMaExtremeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if int(config.bars_q) > 3:
            raise ValueError("bars_q must be <= 3")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        slow = int(config.slow_length)
        fast = int(config.fast_length)
        self._src_window: deque[float] = deque(maxlen=slow + 1)
        self._fast_window: deque[float] = deque(maxlen=fast + 1)
        self._highs: deque[float] = deque(maxlen=3)
        self._lows: deque[float] = deque(maxlen=3)
        self._bar_colors: deque[int] = deque(maxlen=3)
        self._trend = 0
        self._prev_center: float | None = None
        self._prev_low: float | None = None
        self._prev_high: float | None = None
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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if long_sig and self.config.allow_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig and self.config.allow_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        src = ohlc4(open_, high, low, close) if self.config.use_ohlc4 else close

        self._src_window.append(src)
        self._fast_window.append(src)
        self._highs.append(high)
        self._lows.append(low)
        color = bar_color(open_, close)
        self._bar_colors.append(color)

        slow_len = int(self.config.slow_length)
        fast_len = int(self.config.fast_length)
        if len(self._src_window) < slow_len or len(self._fast_window) < fast_len:
            return False, False

        slow_slice = list(self._src_window)[-slow_len:]
        fast_slice = list(self._fast_window)[-fast_len:]
        center = (max(slow_slice) + min(slow_slice)) / 2.0
        center2 = (max(fast_slice) + min(fast_slice)) / 2.0

        prev_center = self._prev_center
        prev_low = self._prev_low
        prev_high = self._prev_high
        if prev_center is not None and prev_low is not None and prev_high is not None:
            if low > center and prev_low > prev_center:
                self._trend = 1
            elif high < center and prev_high < prev_center:
                self._trend = -1

        self._prev_center = center
        self._prev_low = low
        self._prev_high = high

        bars_q = int(self.config.bars_q)
        current = self._bar_colors[-1]
        prev1 = self._bar_colors[-2] if len(self._bar_colors) >= 2 else 0
        prev2 = self._bar_colors[-3] if len(self._bar_colors) >= 3 else 0
        redbars = color_bars_match(bars_q, current, prev1, prev2, bullish=False)
        greenbars = color_bars_match(bars_q, current, prev1, prev2, bullish=True)

        fast_ok_long = low < center2 or not self.config.use_fast_ma_filter
        fast_ok_short = high > center2 or not self.config.use_fast_ma_filter
        up = self._trend == 1 and fast_ok_long and redbars
        dn = self._trend == -1 and fast_ok_short and greenbars
        up2 = high < center and high < center2 and color == -1
        long_sig = up or (up2 and self.config.need_extreme)
        short_sig = dn
        return (long_sig, short_sig) if trade else (False, False)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._src_window.clear()
        self._fast_window.clear()
        self._highs.clear()
        self._lows.clear()
        self._bar_colors.clear()
        self._trend = 0
        self._prev_center = None
        self._prev_low = None
        self._prev_high = None
        self._exit_pending = False
        self._deferred_entry = None
