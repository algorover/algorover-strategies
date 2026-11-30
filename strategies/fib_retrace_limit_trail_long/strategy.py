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

STRATEGY_SLUG = "fib-retrace-limit-trail-long"


def _fib_entry_level(hpivot: float, lpivot: float, level: str) -> float:
    span = hpivot - lpivot
    mapping = {
        "1": lpivot - span,
        "2": lpivot - span * 0.27,
        "3": lpivot + span,
        "4": lpivot + span * 0.21,
        "5": lpivot + span * 0.30,
        "6": lpivot + span * 0.50,
        "7": lpivot + span * 0.62,
        "8": lpivot + span * 0.70,
        "9": lpivot + span * 1.00,
        "10": lpivot + span * 1.27,
    }
    return mapping[level]


class FibRetraceLimitTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_length: PositiveInt = 60
    entry_level: str = "1"
    take_profit_pct: PositiveFloat = 1.0
    dca_pct: float = -1.0
    stop_loss_pct: PositiveFloat = 8.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class FibRetraceLimitTrailLong(Strategy):
    """Fibonacci pivot limit long with moving entry and percent take-profit.

    FMZ index 3581 (Fibonacci-Retracement-Dynamic-Stop-Loss-Strategy.md). Executable Pine
    tracks pivot high/low over ``pivot_length``, selects a Fib level (default level 1 =
    fib10 extension below pivot low), places limit buys, moves the limit when the level
    changes, and closes when ``high`` crosses ``avg + take_profit_pct``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Alert webhook strings and post-fill pause
    timers omitted; limit fills when ``low <= entry`` (bar touch). DCA gate uses Pine
    ``dca = input / leverage * -1`` so the default input ``-1`` is an active 1% block,
    not "disabled". Pivots follow ``dev(highest/lowest, len) ? na : value`` then
    ``fixnan``; signal waits for ``nz(fib10[60])``.

    Managed runtime contract: one long position sized at the touched limit level by
    the shared capital-fraction decision against the Runtime exposure snapshot
    (replacing the legacy ``notional_fraction``). ``leverage`` is both the managed
    sizing leverage and the Pine leverage input that divides ``take_profit_pct`` and
    the DCA gate, as in the source. The source has no loss exit, so a
    ``stop_loss_pct`` stop from the actual average fill is checked on completed bars;
    it cancels orders and latches reduce-only closes until actually flat. A position
    found without a take-profit target (restart) gets it rebuilt from the average
    fill. No entry is made on the bar of a take-profit exit.

    Changelog:
    - 2026-08-17: pivot high/low use 60-bar zero-deviation confirmation (was every new
      Donchian extreme); always store prev signal during warmup; only count a fill after
      a submitted order; take-profit exit stays ahead of pending-gate.
    """

    def __init__(self, config: FibRetraceLimitTrailLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        if config.entry_level not in {str(i) for i in range(1, 11)}:
            raise ValueError("entry_level must be 1-10")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        plen = int(config.pivot_length)
        self._highs: deque[float] = deque(maxlen=plen)
        self._lows: deque[float] = deque(maxlen=plen)
        self._h_series: deque[float] = deque(maxlen=plen)
        self._l_series: deque[float] = deque(maxlen=plen)
        self._hpivot: float | None = None
        self._lpivot: float | None = None
        self._entry: float | None = None
        self._prev_entry: float | None = None
        self._prev_signal = 0
        self._fib_ready_bars = 0
        self._fill_anchor = 0.0
        self._fill_count = 0
        self._pending_limit: float | None = None
        self._profit_target = 0.0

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

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        high = bar.high.as_double()
        low = bar.low.as_double()

        loss_stop = is_long and self._loss_stop_hit(low=low)
        if self._exit_pending or loss_stop or is_short:
            self._advance(bar, trade=True)
            self._pending_limit = None
            self._run_exit_latch(is_long or is_short)
            return

        if is_long and self._profit_target <= 0.0:
            # Restart or lost state: rebuild the source target from the actual fill.
            self._profit_target = self._average_fill() * (1.0 + self._tp_fraction())

        if is_long and self._profit_target > 0.0 and high >= self._profit_target:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._fill_count = 0
            self._fill_anchor = 0.0
            self._profit_target = 0.0
            self._pending_limit = None
            # Keep signal state current; re-entry waits until the exit has filled.
            self._advance(bar, trade=True)
            return

        signal, entry, new_order, move_order = self._advance(bar, trade=True)
        if not signal or entry is None:
            self._pending_limit = None
            return
        if is_long:
            return
        if new_order or move_order or self._pending_limit is None:
            self._pending_limit = entry
        if self._pending_limit is not None and low <= self._pending_limit:
            self._fill_limit(self._pending_limit)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[int, float | None, bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        plen = int(self.config.pivot_length)
        self._highs.append(high)
        self._lows.append(low)

        if len(self._highs) >= plen:
            window_high = max(self._highs)
            self._h_series.append(window_high)
            if len(self._h_series) >= plen and min(self._h_series) == max(self._h_series):
                self._hpivot = window_high
        if len(self._lows) >= plen:
            window_low = min(self._lows)
            self._l_series.append(window_low)
            if len(self._l_series) >= plen and min(self._l_series) == max(self._l_series):
                self._lpivot = window_low

        entry: float | None = None
        signal = 0
        new_order = move_order = False
        if self._hpivot is not None and self._lpivot is not None:
            self._fib_ready_bars += 1
            entry = _fib_entry_level(self._hpivot, self._lpivot, self.config.entry_level)
            dca = float(self.config.dca_pct) / float(self.config.leverage) * -1.0
            filled_block = False
            if self._fill_count > 0 and dca > 0.0:
                filled_block = entry > self._fill_anchor * (1.0 - dca / 100.0)
            if filled_block or self._fib_ready_bars <= 60:
                signal = 0
            else:
                signal = 1
            prev_entry = self._prev_entry
            prev_signal = self._prev_signal
            if trade:
                new_order = signal == 1 and prev_signal == 0
                move_order = (
                    signal == 1
                    and not new_order
                    and entry != prev_entry
                    and prev_entry is not None
                )
            self._entry = entry
            self._prev_entry = entry
            self._prev_signal = signal
        return signal, entry, new_order, move_order

    def _fill_limit(self, price: float) -> None:
        if not self._enter(long=True, price=price):
            return
        self._fill_anchor = price
        self._fill_count += 1
        pos = self.cache.positions_open(instrument_id=self.config.instrument_id)
        avg = float(pos[0].avg_px_open) if pos else price
        self._profit_target = avg * (1.0 + self._tp_fraction())
        self._pending_limit = None

    def _enter(self, *, long: bool, price: float) -> bool:
        if self._has_pending():
            return False
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if long else OrderSide.SELL,
                quantity=quantity,
            ),
        )
        return True

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _tp_fraction(self) -> float:
        return float(self.config.take_profit_pct) / float(self.config.leverage) / 100.0

    # ------------------------------------------------------------ risk exits

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, low: float) -> bool:
        """Percent stop below the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        return low * 100.0 <= average * (100.0 - float(self.config.stop_loss_pct))

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._profit_target = 0.0
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._h_series.clear()
        self._l_series.clear()
        self._hpivot = None
        self._lpivot = None
        self._entry = None
        self._prev_entry = None
        self._prev_signal = 0
        self._fib_ready_bars = 0
        self._fill_anchor = 0.0
        self._fill_count = 0
        self._pending_limit = None
        self._profit_target = 0.0
        self._exit_pending = False
