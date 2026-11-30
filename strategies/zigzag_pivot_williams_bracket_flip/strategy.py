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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "zigzag-pivot-williams-bracket-flip"


class _PivotTracker:
    def __init__(self, depth: int) -> None:
        self._depth = depth
        self._window = depth * 2 + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)

    def update(self, high: float, low: float) -> tuple[float | None, float | None]:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._window:
            return None, None
        highs = list(self._highs)
        lows = list(self._lows)
        center = self._depth
        pivot_high = (
            highs[center]
            if highs[center] >= max(highs[:center] + highs[center + 1 :])
            else None
        )
        pivot_low = (
            lows[center]
            if lows[center] <= min(lows[:center] + lows[center + 1 :])
            else None
        )
        return pivot_high, pivot_low

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class ZigzagPivotWilliamsBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zigzag_depth: PositiveInt = 10
    zigzag_deviation_pct: PositiveFloat = 1.0
    williams_length: PositiveInt = 28
    williams_overbought: float = -20.0
    williams_oversold: float = -80.0
    stop_loss_pct: PositiveFloat = 0.01
    take_profit_pct: PositiveFloat = 0.02
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 120


class ZigzagPivotWilliamsBracketFlip(Strategy):
    """ZigZag pivot direction with Williams %R cross entries and percent brackets.

    FMZ index 5372 (Trend-Momentum-Strategy-Multi-Period-Dynamic-ZigZag-Wave-Timing-System.md).
    Executable Pine: long when ``zz_dir == 1`` and ``crossover(williams_r, oversold)``;
    short when ``zz_dir == -1`` and ``crossunder(williams_r, overbought)``; bracket
    stop 1% / take 2%. Source ``period: 2d`` → ``1-DAY-LAST-EXTERNAL`` (Binance no
    2d); depth 5→10, Williams length 14→28, warmup 60→120 keep the same lookback.
    Review 2026-08-21: align class default warmup with 2d→1d rescale.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; the
    brackets are then fixed from the entry signal close. A stop/limit hit cancels
    orders and latches reduce-only closes until actually flat. After a restart
    without bracket state the brackets are rebuilt from the actual average fill.
    """

    def __init__(self, config: ZigzagPivotWilliamsBracketFlipConfig) -> None:
        super().__init__(config)
        if not -100.0 <= config.williams_oversold < config.williams_overbought <= 0.0:
            raise ValueError("Williams %R bands must satisfy -100 <= oversold < overbought <= 0")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be a fraction in [0.0001, 1)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        depth = int(config.zigzag_depth)
        self._pivots = _PivotTracker(depth)
        wpr_len = int(config.williams_length)
        self._highs: deque[float] = deque(maxlen=wpr_len)
        self._lows: deque[float] = deque(maxlen=wpr_len)
        self._last_pivot_high: float | None = None
        self._last_pivot_low: float | None = None
        self._zz_dir = 0
        self._prev_williams: float | None = None
        self._stop_price = 0.0
        self._take_profit = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        # A staged reversal that could not open before the next bar is stale.
        self._pending_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (is_long and self._bracket_hit(long=True, high=high, low=low)) or (
            is_short and self._bracket_hit(long=False, high=high, low=low)
        )
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None or self._has_pending():
            return
        position_open = is_long or is_short
        if signals["long"]:
            if not is_long:
                self._open_or_stage(
                    OrderSide.BUY, close, position_open=position_open, close_sent=False,
                )
        elif signals["short"]:
            if not is_short:
                self._open_or_stage(
                    OrderSide.SELL, close, position_open=position_open, close_sent=False,
                )

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild missing brackets (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if not (is_long or is_short) or self._stop_price > 0.0:
            return True
        average = self._average_entry()
        if average <= 0.0:
            return False
        self._set_brackets(entry=average, long=is_long)
        return True

    def _set_brackets(self, *, entry: float, long: bool) -> None:
        stop_pct = float(self.config.stop_loss_pct)
        take_pct = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit = entry * (1.0 + take_pct)
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit = entry * (1.0 - take_pct)

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit
        return high >= self._stop_price or low <= self._take_profit

    def _williams_r(self, close: float) -> float | None:
        if len(self._highs) < int(self.config.williams_length):
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        span = hh - ll
        if span == 0.0:
            return None
        return -100.0 * (hh - close) / span

    def _update_zigzag(self, pivot_high: float | None, pivot_low: float | None) -> None:
        dev = float(self.config.zigzag_deviation_pct) / 100.0
        if pivot_high is not None and self._zz_dir != -1:
            candidate = pivot_high
            if self._last_pivot_high is None or candidate > self._last_pivot_high * (1.0 + dev):
                self._last_pivot_high = candidate
                self._zz_dir = -1
        if pivot_low is not None and self._zz_dir != 1:
            candidate = pivot_low
            if self._last_pivot_low is None or candidate < self._last_pivot_low * (1.0 - dev):
                self._last_pivot_low = candidate
                self._zz_dir = 1

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        pivot_high, pivot_low = self._pivots.update(high, low)
        self._update_zigzag(pivot_high, pivot_low)
        williams = self._williams_r(close)
        prev_williams = self._prev_williams
        long_sig = short_sig = False
        if williams is not None and prev_williams is not None and trade:
            oversold = float(self.config.williams_oversold)
            overbought = float(self.config.williams_overbought)
            cross_up = prev_williams <= oversold < williams
            cross_down = prev_williams >= overbought > williams
            long_sig = self._zz_dir == 1 and cross_up
            short_sig = self._zz_dir == -1 and cross_down
        if williams is not None:
            self._prev_williams = williams
        if not trade:
            return {"long": False, "short": False}
        return {"long": long_sig, "short": short_sig}

    def _open(self, side: OrderSide, close: float) -> None:
        if self._enter(side, close):
            self._set_brackets(entry=close, long=side == OrderSide.BUY)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit = 0.0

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

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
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
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
        self._open(*pending)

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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._highs.clear()
        self._lows.clear()
        self._last_pivot_high = None
        self._last_pivot_low = None
        self._zz_dir = 0
        self._prev_williams = None
        self._clear_brackets()
        self._pending_entry = None
        self._exit_pending = False
