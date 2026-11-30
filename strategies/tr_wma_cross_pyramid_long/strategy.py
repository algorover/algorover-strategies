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
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tr-wma-cross-pyramid-long"


def _wma(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    denom = sum(weights)
    return sum(value * weight for value, weight in zip(window, weights)) / denom


class TrWmaCrossPyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    slow_length: PositiveInt = 30
    smooth_length: PositiveInt = 10
    max_pyramid_legs: PositiveInt = 5
    add_loss_pct: float = -6.0
    stop_loss_pct: PositiveFloat = 30.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01875
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TrWmaCrossPyramidLong(Strategy):
    """True-range WMA cross-period pyramid long with profit-gated exit.

    FMZ index 3526 (True-Range-Based-Weighted-Moving-Average-Cross-Period-Strategy.md).
    Executable Pine builds ``ind = wma(wma(upTR,fast)-wma(downTR,fast) -
    (wma(upTR,slow)-wma(downTR,slow)), smooth)``. Long legs pyramid on fresh long
    turns below zero while floating PnL below ``safe`` (-6%); ``strategy.close_all``
    when short turn above zero and open profit positive. Pine contract sizing
    ``50000/(16*close)`` with 1/1/2/4/8 multipliers → frozen-equity leg fractions.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-14: review — profit exit uses persistent ``short_sig`` (Pine
    ``short and min_prof``), not ``short_fresh`` only; profit exit before pending gate.

    Managed runtime (Strategy Refactor V3): each leg is one
    ``capital_fraction_decision`` of base ``order_fraction`` (legacy
    ``notional_fraction / 16``) times the source multiplier 1/1/2/4/8 as a bounded
    ``strategy_size_multiplier``; filled legs and reserved opening orders count
    against the cap and the source bounds a cycle to five legs (16 base units).
    Added loss exit: a completed-bar low at or below ``stop_loss_pct`` under the
    actual average fill cancels orders and closes reduce-only through a persistent
    latch until flat with nothing pending; the profit exit uses the same latch.
    After a restart the open position gets the average-fill stop but no further
    legs; a long without a usable average price is latch-closed.
    Changelog 2026-09-26: Strategy Refactor V3 managed legs, stop and exit latch.
    """

    _LEG_MULTS = (1, 1, 2, 4, 8)

    def __init__(self, config: TrWmaCrossPyramidLongConfig) -> None:
        super().__init__(config)
        max_legs = int(config.max_pyramid_legs)
        if max_legs != len(self._LEG_MULTS):
            raise ValueError("max_pyramid_legs must match leg multiplier table")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * sum(self._LEG_MULTS) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction * 16 leg units exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tr = AverageTrueRange(1)
        hist_len = max(config.slow_length, config.fast_length, config.smooth_length) + 5
        self._up_tr: deque[float] = deque(maxlen=hist_len)
        self._down_tr: deque[float] = deque(maxlen=hist_len)
        self._diff_hist: deque[float] = deque(maxlen=hist_len)
        self._ind_hist: deque[float] = deque(maxlen=4)
        self._prev_long_sig = False
        self._prev_short_sig = False
        self._prev_close: float | None = None
        self._legs = 0
        self._cycle_active = False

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
        if signals is None:
            return

        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)

        if self._exit_pending:
            self._latch_exit(not self.portfolio.is_flat(instrument_id))
            if self._exit_pending:
                return
            is_long = False

        if is_long:
            avg = self._average_entry()
            if avg <= 0.0 or bar.low.as_double() * 100.0 <= avg * (
                100.0 - float(self.config.stop_loss_pct)
            ):
                self._latch_exit(True)
                return

        if is_long and signals["short_sig"] and self._open_profit_pct(close) > 0.0:
            self._latch_exit(True)
            return

        if self._has_pending():
            return

        if signals["long_fresh"]:
            if self._legs == 0 and not is_long:
                self._cycle_active = True
            if self._legs < int(self.config.max_pyramid_legs):
                allow = self._legs == 0 or self._open_profit_pct(close) < float(self.config.add_loss_pct)
                if allow and self._cycle_active:
                    self._enter_leg(close, self._legs)
                    self._legs += 1

        if not is_long and self._legs == 0:
            self._cycle_active = False

    def _latch_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with nothing pending."""
        self._exit_pending = True
        self._reset_cycle()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        return float(positions[0].avg_px_open) if positions else 0.0

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        self._prev_close = close
        if prev_close is None:
            return None

        self._tr.update_raw(high, low, close)
        if not self._tr.initialized:
            return None

        tr_val = float(self._tr.value)
        up = tr_val if close > prev_close else 0.0
        down = tr_val if close < prev_close else 0.0
        self._up_tr.append(up)
        self._down_tr.append(down)

        fast = int(self.config.fast_length)
        slow = int(self.config.slow_length)
        smooth = int(self.config.smooth_length)
        fast_up = _wma(self._up_tr, fast)
        fast_down = _wma(self._down_tr, fast)
        slow_up = _wma(self._up_tr, slow)
        slow_down = _wma(self._down_tr, slow)
        if None in (fast_up, fast_down, slow_up, slow_down):
            return None

        self._diff_hist.append((fast_up - fast_down) - (slow_up - slow_down))
        ind = _wma(self._diff_hist, smooth)
        if ind is None:
            return None

        ind_values = list(self._ind_hist)
        long_sig = False
        short_sig = False
        if len(ind_values) >= 2:
            ind_2 = ind_values[-2]
            ind_1 = ind_values[-1]
            long_sig = ind_1 < ind and ind_2 < ind_1 and ind < 0.0
            short_sig = ind_1 > ind and ind_2 > ind_1 and ind > 0.0

        long_fresh = long_sig and not self._prev_long_sig
        short_fresh = short_sig and not self._prev_short_sig
        self._ind_hist.append(ind)
        self._prev_long_sig = long_sig
        self._prev_short_sig = short_sig

        if not trade:
            return None
        return {
            "long_fresh": long_fresh,
            "short_fresh": short_fresh,
            "short_sig": short_sig,
        }

    def _reset_cycle(self) -> None:
        self._legs = 0
        self._cycle_active = False

    def _open_profit_pct(self, close: float) -> float:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return 0.0
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return 0.0
        return (close - entry) / entry * 100.0

    def _enter_leg(self, price: float, leg_index: int) -> None:
        quantity = self._leg_qty(price, leg_index)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _leg_qty(self, price: float, leg_index: int = 0):
        """Size one leg from the Runtime snapshot; filled legs and reservations count."""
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
                strategy_size_multiplier=float(TrWmaCrossPyramidLong._LEG_MULTS[leg_index]),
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
                     "strategy_size_multiplier": float(TrWmaCrossPyramidLong._LEG_MULTS[leg_index]),
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tr.reset()
        self._up_tr.clear()
        self._down_tr.clear()
        self._diff_hist.clear()
        self._ind_hist.clear()
        self._prev_long_sig = False
        self._prev_short_sig = False
        self._prev_close = None
        self._legs = 0
        self._cycle_active = False
        self._exit_pending = False
