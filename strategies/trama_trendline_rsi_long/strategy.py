from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from collections import deque
from datetime import datetime, timedelta, timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "trama-trendline-rsi-long"


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class PineRma:
    """Pine ``ta.rma``: SMA seed, then Wilder recurrence."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._seed: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._seed.append(src)
            if len(self._seed) >= self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + src) / self.period
        return self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class TramaTrendlineRsiLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    trama_length: PositiveInt = 99
    trend_length: PositiveInt = 14
    trend_slope: PositiveFloat = 1.0
    rsi_length: PositiveInt = 14
    rsi_exit: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 90


class TramaTrendlineRsiLong(Strategy):
    """TRAMA trend filter with pivot trendline breakout and RSI exit.

    FMZ index 3598 (Trend-Breakout-Strategy-Based-on-Adaptive-MA-and-Trendlines.md).
    Executable Pine: long when ``close > ama`` and ``ta.crossover(close, upper)`` with
    one entry per calendar month; ``strategy.close`` when ``rsi > 70``. Source
    ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``. Opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under
    the Runtime exposure cap. V3 adds ``stop_loss_pct`` from the actual average fill (not in
    the source) with a reduce-only exit latch.
    Review 2026-08-17: RSI RMA uses SMA seed; one-per-month lock advances during
    warmup; Pine ``entry`` then ``close`` so an RSI-exit bar does not re-open.
    """

    def __init__(self, config: TramaTrendlineRsiLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        trama = int(config.trama_length)
        trend = int(config.trend_length)
        self._highs: deque[float] = deque(maxlen=trama + 1)
        self._lows: deque[float] = deque(maxlen=trama + 1)
        self._tc_hist: deque[float] = deque(maxlen=trama)
        self._ama: float | None = None
        self._pivot_window: deque[float] = deque(maxlen=trend * 2 + 1)
        self._upper = 0.0
        self._slope = float(config.trend_slope)
        self._rsi_up = PineRma(int(config.rsi_length))
        self._rsi_down = PineRma(int(config.rsi_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._last_entry_month: int | None = None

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

        leftover_pending = self._has_pending()
        long_sig, exit_sig = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
            leftover_pending = False

        if exit_sig and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        # Pine: strategy.entry then strategy.close. Same-bar both => net flat.
        if leftover_pending or not long_sig or is_long or exit_sig:
            return
        self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._highs.append(high)
        self._lows.append(low)
        need = int(self.config.trama_length)
        if len(self._highs) > need:
            window_high = max(list(self._highs)[-need:])
            prev_window_high = max(list(self._highs)[-need - 1 : -1])
            window_low = min(list(self._lows)[-need:])
            prev_window_low = min(list(self._lows)[-need - 1 : -1])
            hh = 1.0 if window_high > prev_window_high else 0.0
            ll = 1.0 if window_low < prev_window_low else 0.0
            self._tc_hist.append(1.0 if (hh or ll) else 0.0)

        ama_ready = False
        if len(self._tc_hist) >= int(self.config.trama_length):
            tc = (sum(self._tc_hist) / len(self._tc_hist)) ** 2
            if self._ama is None:
                self._ama = close
            else:
                self._ama = self._ama + tc * (close - self._ama)
            ama_ready = True

        trend_len = int(self.config.trend_length)
        self._pivot_window.append(high)
        pivot_high: float | None = None
        if len(self._pivot_window) == trend_len * 2 + 1:
            center = trend_len
            values = list(self._pivot_window)
            candidate = values[center]
            if all(candidate >= values[i] for i in range(len(values)) if i != center):
                pivot_high = candidate

        if pivot_high is not None:
            self._upper = pivot_high
            self._slope = float(self.config.trend_slope)
        elif self._upper > 0.0:
            self._upper -= self._slope

        prev_close = self._prev_close
        prev_upper = self._prev_upper
        self._prev_close = close
        self._prev_upper = self._upper if self._upper > 0.0 else prev_upper

        rsi_ready = False
        rsi_value = 0.0
        if prev_close is not None:
            change = close - prev_close
            up = max(change, 0.0)
            down = max(-change, 0.0)
            self._rsi_up.update(up)
            self._rsi_down.update(down)
            up_rma = self._rsi_up.value
            down_rma = self._rsi_down.value
            if up_rma is not None and down_rma is not None:
                if down_rma == 0.0:
                    rsi_value = 100.0
                elif up_rma == 0.0:
                    rsi_value = 0.0
                else:
                    rsi_value = 100.0 - (100.0 / (1.0 + up_rma / down_rma))
                rsi_ready = True

        long_sig = exit_sig = False
        if ama_ready and self._ama is not None and prev_close is not None and prev_upper is not None:
            ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
            current_month = ts.month
            crossed = crossed_over(prev_close, prev_upper, close, self._upper)
            month_ok = self._last_entry_month is None or self._last_entry_month != current_month
            if close > self._ama and crossed and month_ok and self._upper > 0.0:
                self._last_entry_month = current_month
                if trade:
                    long_sig = True
            if trade and rsi_ready and rsi_value > float(self.config.rsi_exit):
                exit_sig = True

        return long_sig, exit_sig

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        trama = int(self.config.trama_length)
        trend = int(self.config.trend_length)
        self._highs = deque(maxlen=trama + 1)
        self._lows = deque(maxlen=trama + 1)
        self._tc_hist = deque(maxlen=trama)
        self._ama = None
        self._pivot_window = deque(maxlen=trend * 2 + 1)
        self._upper = 0.0
        self._slope = float(self.config.trend_slope)
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._prev_close = None
        self._prev_upper = None
        self._last_entry_month = None
