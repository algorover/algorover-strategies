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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "gann-channel-ma-cross-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class GannChannelMaCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_lookback: PositiveInt = 90
    mid_level_ratio: PositiveFloat = 0.6725
    high_level_ratio: PositiveFloat = 1.0
    fast_ma_length: PositiveInt = 10
    slow_ma_length: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GannChannelMaCrossFlip(Strategy):
    """Gann-style channel levels with MA cross long/short flips.

    FMZ index 4783 (标定值或均线交叉策略.md). Pine absolute BTC levels HGH=10000 and
    MMD=6725 converted to rolling channel ratios (6725/10000 = 0.6725 mid, 1.0 high).
    Buy when prior close below mid channel or MA10 crosses above MA30; sell when prior
    close above high channel or MA10 crosses below MA30. Eight percent stop from entry.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The ``stop_loss_pct`` stop is measured from the actual average fill (so it
    survives a restart), checked on completed bars, cancels orders and latches
    reduce-only closes until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, average-fill stop and exit latch (replaces the in-memory signal-close
    entry price).
    """

    def __init__(self, config: GannChannelMaCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lookback = int(config.channel_lookback)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._prev_close: float | None = None
        self._fast_ma = SimpleMovingAverage(int(config.fast_ma_length))
        self._slow_ma = SimpleMovingAverage(int(config.slow_ma_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None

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
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return
        buy_condition, sell_condition = signals
        closing = (is_long and sell_condition) or (is_short and buy_condition)
        if closing:
            is_long = is_short = False
        side = None
        if buy_condition and not is_long:
            side = OrderSide.BUY
        elif sell_condition and not is_short:
            side = OrderSide.SELL
        close = bar.close.as_double()
        if closing:
            if side is not None:
                self._reverse(side, close)
            else:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side is not None:
            self._enter(side, close)

    def _channel_levels(self) -> tuple[float, float] | None:
        if len(self._highs) < int(self.config.channel_lookback):
            return None
        highest = max(self._highs)
        lowest = min(self._lows)
        span = highest - lowest
        mid = lowest + span * float(self.config.mid_level_ratio)
        high_level = lowest + span * float(self.config.high_level_ratio)
        return mid, high_level

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        self._fast_ma.update_raw(close)
        self._slow_ma.update_raw(close)
        if not self._fast_ma.initialized or not self._slow_ma.initialized:
            self._prev_close = close
            self._highs.append(high)
            self._lows.append(low)
            if self._fast_ma.initialized:
                self._prev_fast = self._fast_ma.value
            if self._slow_ma.initialized:
                self._prev_slow = self._slow_ma.value
            return None

        levels = self._channel_levels()
        if levels is None or prev_close is None or prev_fast is None or prev_slow is None:
            self._prev_close = close
            self._highs.append(high)
            self._lows.append(low)
            self._prev_fast = self._fast_ma.value
            self._prev_slow = self._slow_ma.value
            return None

        mid_level, high_level = levels
        fast = self._fast_ma.value
        slow = self._slow_ma.value
        buy_condition = prev_close < mid_level or _crossed_over(prev_fast, prev_slow, fast, slow)
        sell_condition = prev_close > high_level or _crossed_under(prev_fast, prev_slow, fast, slow)

        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)
        self._prev_fast = fast
        self._prev_slow = slow

        return buy_condition, sell_condition

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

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

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._prev_fast = None
        self._prev_slow = None
        self._pending_reversal = None
        self._exit_pending = False
        self._fast_ma.reset()
        self._slow_ma.reset()
