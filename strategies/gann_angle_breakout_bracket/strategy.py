from __future__ import annotations

import math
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

STRATEGY_SLUG = "gann-angle-breakout-bracket"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class GannAngleBreakoutBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gann_angle_up: PositiveFloat = 45.0
    gann_angle_down: PositiveFloat = 45.0
    swing_length: PositiveInt = 14
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    fill_stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GannAngleBreakoutBracket(Strategy):
    """Gann angle line breakouts with percent bracket refreshed each bar.

    FMZ index 3508 (Dynamic-Trend-Following-Trading-Strategy-Based-on-Gann-Angles.md).
    Pine draws rising/falling angle lines from swing low/high pivots; long on
    ``crossover(close, gann_up)``, short on ``crossunder(close, gann_down)``; each bar
    refreshes ``strategy.exit`` limits/stops from current close percentages.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-14: anchor Gann lines at pivot confirmation bar_index (Pine
    ``valuewhen``), not pivot offset bar.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The source bracket is re-anchored on every close, so it is not a loss exit;
    an added ``fill_stop_loss_pct`` stop from the actual average fill is checked on
    completed bars, cancels orders and latches reduce-only closes until flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    flip, fill_stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GannAngleBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        if not 0.1 <= config.fill_stop_loss_pct < 100.0:
            raise ValueError("fill_stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.swing_length)
        self._highs: deque[float] = deque(maxlen=length * 2 + 3)
        self._lows: deque[float] = deque(maxlen=length * 2 + 3)
        self._bar_index = 0
        self._swing_high: float | None = None
        self._swing_low: float | None = None
        self._swing_high_bar: int | None = None
        self._swing_low_bar: int | None = None
        self._prev_close: float | None = None
        self._prev_gann_up: float | None = None
        self._prev_gann_down: float | None = None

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
        signals = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        loss_stop = (is_long or is_short) and self._loss_stop_hit(long=is_long, high=high, low=low)
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            return
        if signals is None:
            return

        long_sig, short_sig, _gann_up, _gann_down = signals
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        bracket_hit = False
        if is_long:
            take_profit = close * (1.0 + tp_ratio)
            stop_price = close * (1.0 - sl_ratio)
            bracket_hit = high >= take_profit or low <= stop_price
        elif is_short:
            take_profit = close * (1.0 - tp_ratio)
            stop_price = close * (1.0 + sl_ratio)
            bracket_hit = low <= take_profit or high >= stop_price
        if bracket_hit:
            # The reduce-only close is in flight; no entry on the same bar.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close, is_short)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close, is_long)

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._reverse(side, price)
        else:
            self._enter(side, price)

    def _gann_lines(self) -> tuple[float | None, float | None]:
        up_slope = math.tan(float(self.config.gann_angle_up) * math.pi / 180.0)
        down_slope = math.tan(float(self.config.gann_angle_down) * math.pi / 180.0)
        gann_up = gann_down = None
        if self._swing_low is not None and self._swing_low_bar is not None:
            gann_up = self._swing_low + up_slope * (self._bar_index - self._swing_low_bar)
        if self._swing_high is not None and self._swing_high_bar is not None:
            gann_down = self._swing_high - down_slope * (self._bar_index - self._swing_high_bar)
        return gann_up, gann_down

    def _update_swings(self) -> None:
        length = int(self.config.swing_length)
        need = length * 2 + 1
        if len(self._highs) < need or len(self._lows) < need:
            return
        highs = list(self._highs)
        lows = list(self._lows)
        pivot_high = highs[length]
        pivot_low = lows[length]
        window_high = highs[:need]
        window_low = lows[:need]
        if pivot_high == max(window_high):
            self._swing_high = pivot_high
            self._swing_high_bar = self._bar_index
        if pivot_low == min(window_low):
            self._swing_low = pivot_low
            self._swing_low_bar = self._bar_index

    def _advance(self, bar: Bar, *, trade: bool):
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._update_swings()
        gann_up, gann_down = self._gann_lines()
        long_sig = short_sig = False
        if trade and self._prev_close is not None and gann_up is not None and gann_down is not None:
            prev_up = self._prev_gann_up if self._prev_gann_up is not None else gann_up
            prev_down = self._prev_gann_down if self._prev_gann_down is not None else gann_down
            long_sig = _crossed_over(self._prev_close, prev_up, close, gann_up)
            short_sig = _crossed_under(self._prev_close, prev_down, close, gann_down)
        self._prev_close = close
        self._prev_gann_up = gann_up
        self._prev_gann_down = gann_down
        self._bar_index += 1
        if not trade or gann_up is None or gann_down is None:
            return None
        return long_sig, short_sig, gann_up, gann_down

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
        pct = float(self.config.fill_stop_loss_pct)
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
        self._pending_reversal = None
        self._exit_pending = False
        self._highs.clear()
        self._lows.clear()
        self._bar_index = 0
        self._swing_high = None
        self._swing_low = None
        self._swing_high_bar = None
        self._swing_low_bar = None
        self._prev_close = None
        self._prev_gann_up = None
        self._prev_gann_down = None
