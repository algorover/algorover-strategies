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


STRATEGY_SLUG = "wavetrend-os-level-pct-bracket-flip"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class WavetrendOsLevelPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    channel_length: PositiveInt = 30
    average_length: PositiveInt = 63
    signal_length: PositiveInt = 12
    ob_level_1: float = 60.0
    ob_level_2: float = 53.0
    os_level_1: float = -60.0
    os_level_2: float = -53.0
    stop_loss_pct: PositiveFloat = 50.0
    take_profit_pct: PositiveFloat = 5.0
    trailing_stop_pct: PositiveFloat = 3.0
    trailing_step_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class WavetrendOsLevelPctBracketFlip(Strategy):
    """LazyBear WaveTrend wt1 crossing OB/OS levels with pct bracket management.

    FMZ index 4311 (Multi-Wave-Trend-Crossing-Risk-Management-Quantitative-Strategy.md).
    Pine long on ``crossover(wt1, osLevel1|osLevel2)``; short on ``crossunder(wt1, obLevel*)``;
    fixed pct stop/take and trailing stop refreshed on entry. Source ``period: 3h`` remapped to
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); lengths scaled 3× (10→30, 21→63, 4→12).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    bracket (pct stop, take-profit, trailing stop that starts ``trailing_stop_pct`` from the
    entry) is seeded when the entry is sized and submitted; a hit cancels orders and
    latches reduce-only closes until flat with nothing pending. After a restart an open
    position without a bracket record gets it re-seeded from the actual average entry; a
    net position without a strategy position record is closed. A reversal closes first and
    opens the new side only once flat with nothing pending.
    """

    def __init__(self, config: WavetrendOsLevelPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        if not 0.1 <= config.trailing_stop_pct <= 99.99:
            raise ValueError("trailing_stop_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._esa: float | None = None
        self._d: float | None = None
        self._wt1: float | None = None
        self._prev_wt1: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=int(config.signal_length))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._position_side = 0
        self._exit_pending = False
        self._deferred_entry: tuple | None = None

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(high, low, close, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                if not self._has_pending():
                    self._advance(bar, trade=False)
                return
            is_long = is_short = False

        if self._has_pending():
            return

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        if long_sig:
            self._act(OrderSide.BUY, close, same=is_long, opposite=is_short)
        elif short_sig:
            self._act(OrderSide.SELL, close, same=is_short, opposite=is_long)

    def _act(self, side: OrderSide, close: float, *, same: bool, opposite: bool) -> None:
        if opposite:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif same:
            # Source refreshes the bracket on a repeated same-side signal.
            self._seed_brackets(side, close)
        else:
            self._enter(side, close)

    def _bracket_exit(self, high: float, low: float, close: float, *, is_long: bool) -> bool:
        """Trail update plus bracket check; re-seeds a missing bracket from the actual entry."""
        if self._position_side != (1 if is_long else -1):
            entry = self._avg_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._seed_brackets(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        self._update_trail(close)
        return self._bracket_hit(high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0
        n1 = int(self.config.channel_length)
        n2 = int(self.config.average_length)
        self._esa = ema_next(self._esa, ap, n1)
        self._d = ema_next(self._d, abs(ap - self._esa), n1)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._wt1 = ema_next(self._wt1, ci, n2)
        if self._wt1 is not None:
            self._wt1_history.append(self._wt1)
        if self._wt1 is None or self._prev_wt1 is None:
            self._prev_wt1 = self._wt1
            return None
        wt1 = self._wt1
        prev = self._prev_wt1
        self._prev_wt1 = wt1
        if not trade:
            return None
        os1 = float(self.config.os_level_1)
        os2 = float(self.config.os_level_2)
        ob1 = float(self.config.ob_level_1)
        ob2 = float(self.config.ob_level_2)
        long_sig = _crossed_over(prev, os1, wt1, os1) or _crossed_over(prev, os2, wt1, os2)
        short_sig = _crossed_under(prev, ob1, wt1, ob1) or _crossed_under(prev, ob2, wt1, ob2)
        return long_sig, short_sig

    def _seed_brackets(self, side: OrderSide, entry: float) -> None:
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = float(self.config.take_profit_pct) / 100.0
        trail_pct = float(self.config.trailing_stop_pct) / 100.0
        if side == OrderSide.BUY:
            self._stop_price = entry * (1.0 - stop_pct)
            self._take_profit_price = entry * (1.0 + tp_pct)
            self._trail_stop = entry * (1.0 - trail_pct)
            self._position_side = 1
        else:
            self._stop_price = entry * (1.0 + stop_pct)
            self._take_profit_price = entry * (1.0 - tp_pct)
            self._trail_stop = entry * (1.0 + trail_pct)
            self._position_side = -1

    def _update_trail(self, close: float) -> None:
        step_pct = float(self.config.trailing_step_pct) / 100.0
        if self._position_side > 0:
            candidate = close * (1.0 - float(self.config.trailing_stop_pct) / 100.0)
            if candidate > self._trail_stop + close * step_pct:
                self._trail_stop = candidate
            self._stop_price = max(self._stop_price, self._trail_stop)
        elif self._position_side < 0:
            candidate = close * (1.0 + float(self.config.trailing_stop_pct) / 100.0)
            if candidate < self._trail_stop - close * step_pct:
                self._trail_stop = candidate
            self._stop_price = min(self._stop_price, self._trail_stop)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._position_side > 0:
            return low <= self._stop_price or high >= self._take_profit_price
        if self._position_side < 0:
            return high >= self._stop_price or low <= self._take_profit_price
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_stop = 0.0
        self._position_side = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self._seed_brackets(side, price)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def _avg_entry(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_brackets()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._esa = None
        self._d = None
        self._wt1 = None
        self._prev_wt1 = None
        self._wt1_history.clear()
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
