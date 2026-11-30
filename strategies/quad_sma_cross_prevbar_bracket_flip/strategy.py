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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "quad-sma-cross-prevbar-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class QuadSmaCrossPrevbarBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast: PositiveInt = 21
    ma_mid: PositiveInt = 50
    ma_slow: PositiveInt = 100
    ma_trend: PositiveInt = 200
    swing_lookback: PositiveInt = 2
    stop_buffer_pct: PositiveFloat = 0.005
    tp_range_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QuadSmaCrossPrevbarBracketFlip(Strategy):
    """Quad SMA price-cross flip with prior-bar swing brackets.

    FMZ index 4064 (Crossover-Strategy-between-Multiple-Moving-Averages.md).
    Long on ``crossover(close, ma*)`` for any of SMA 21/50/100/200; short on
    ``crossunder``. Stops at two-bar swing low/high with 0.5% buffer; take-profit
    extends three times the two-bar range beyond the swing. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-18: crossover uses prior-bar MA values (Pine ``ma[1]``), not
    the same post-update MA on both sides of the cross test.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. A swing-bracket hit cancels open orders and closes reduce-only,
    latching until flat with nothing pending. A position without a strategy record or
    without a recorded bracket (for example after a restart) is closed through the
    same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    exit latch and restart protection.
    """

    def __init__(self, config: QuadSmaCrossPrevbarBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_buffer_pct < 1.0:
            raise ValueError("stop_buffer_pct must be at least 0.0001 and below 1")
        if config.tp_range_mult <= 0.0:
            raise ValueError("tp_range_mult must be positive")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._mas = [
            SimpleMovingAverage(int(config.ma_fast)),
            SimpleMovingAverage(int(config.ma_mid)),
            SimpleMovingAverage(int(config.ma_slow)),
            SimpleMovingAverage(int(config.ma_trend)),
        ]
        self._lows: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._highs: deque[float] = deque(maxlen=int(config.swing_lookback))
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._risk_exit(high=high, low=low, long=is_long)
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
            self._clear_brackets()
        if self._has_pending():
            return

        side = None
        if long_sig and not is_long:
            side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        self._clear_brackets()
        self._arm_brackets(high=high, low=low, long=side == OrderSide.BUY)
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _risk_exit(self, *, high: float, low: float, long: bool) -> bool:
        """Bracket hit, or a position without a strategy record or recorded bracket."""
        if self._strategy_entry() is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No recorded swing bracket (e.g. after a restart): exit rather than hold unprotected.
            return True
        return self._bracket_hit(high=high, low=low, long=long)

    def _swing_levels(self) -> tuple[float, float] | None:
        if len(self._lows) < int(self.config.swing_lookback):
            return None
        return min(self._lows), max(self._highs)

    def _arm_brackets(self, *, high: float, low: float, long: bool) -> None:
        swing = self._swing_levels()
        if swing is None:
            return
        lowest_low, highest_high = swing
        span = lowest_low - highest_high
        mult = float(self.config.tp_range_mult)
        buf = float(self.config.stop_buffer_pct)
        if long:
            self._stop_price = lowest_low * (1.0 - buf)
            self._take_profit_price = lowest_low - mult * span
        else:
            self._stop_price = highest_high * (1.0 + buf)
            self._take_profit_price = highest_high + mult * span

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low < self._stop_price or high > self._take_profit_price
        return high > self._stop_price or low < self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._lows.append(bar.low.as_double())
        self._highs.append(bar.high.as_double())
        long_sig = short_sig = False
        all_init = all(ma.initialized for ma in self._mas)
        ready = all_init and self._prev_close is not None
        if trade and ready:
            prev = self._prev_close
            assert prev is not None
            for ma in self._mas:
                prev_ma = float(ma.value)
                ma.update_raw(close)
                cur_ma = float(ma.value)
                if _crossed_over(prev, prev_ma, close, cur_ma):
                    long_sig = True
                if _crossed_under(prev, prev_ma, close, cur_ma):
                    short_sig = True
        else:
            for ma in self._mas:
                ma.update_raw(close)
        if ready or all(ma.initialized for ma in self._mas):
            self._prev_close = close
        return long_sig, short_sig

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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

    def on_reset(self) -> None:
        for ma in self._mas:
            ma.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_close = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
