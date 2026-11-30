from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ema-rsi-primed-flip"


def _chebyshev_rsi(close: float, prev_close: float | None) -> tuple[float | None, float]:
    if prev_close is None:
        return None, close
    up = max(close - prev_close, 0.0)
    down = max(prev_close - close, 0.0)
    if down == 0.0:
        return 100.0, close
    rs = up / down
    return 100.0 - (100.0 / (1.0 + rs)), close


class TripleEmaRsiPrimedFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length_1: PositiveInt = 21
    ema_length_2: PositiveInt = 50
    ema_length_3: PositiveInt = 200
    rsi_overbought: PositiveFloat = 94.0
    rsi_neutral: PositiveFloat = 50.0
    rsi_oversold: PositiveFloat = 4.0
    warmup_days: PositiveInt = 250
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleEmaRsiPrimedFlip(Strategy):
    """Chebyshev RSI with triple EMA rebound long and overbought short legs.

    FMZ index 3760 (多周期RSI动量与三重EMA趋势跟踪复合策略-Multi-Period-RSI-Momentum-and-
    Triple-EMA-Trend-Following-Composite-Strategy.md). Short on RSI > 94, cover < 4 or cross
    above neutral; long on EMA200 breakdown rebound above stored close; exit long on RSI > 94
    or cross below neutral. Narrative 1m/5m MTF is absent in executable Pine; source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source leg flags and signal order are unchanged; the bar's net action is executed once.
    A reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with no pending orders; an entry into an already open
    same-side position does not add. When a short and a long entry fire on the same bar
    (the source submitted offsetting orders) the net result is flat. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry, clears the leg flags as a source
    exit would, and latches until flat with nothing pending.
    """

    def __init__(self, config: TripleEmaRsiPrimedFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._ema1 = ExponentialMovingAverage(int(config.ema_length_1))
        self._ema2 = ExponentialMovingAverage(int(config.ema_length_2))
        self._ema3 = ExponentialMovingAverage(int(config.ema_length_3))
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._prev_close_bar: float | None = None
        self._last_bearish_close: float | None = None
        self._in_short = False
        self._in_long = False
        self._short_be = False
        self._long_be = False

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
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if stop_hit:
            # The position is being closed: reset the leg flags like a source exit.
            self._in_long = self._in_short = False
            self._long_be = self._short_be = False
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return

        close_now = False
        entries: list[OrderSide] = []
        if state["short_entry"] and not self._in_short:
            close_now = close_now or is_long
            entries.append(OrderSide.SELL)
            self._in_short = True
            self._in_long = False
            self._short_be = False

        if state["short_exit"] and self._in_short and is_short:
            close_now = True
            self._in_short = False
            self._short_be = False

        if state["short_be"] and self._in_short and is_short:
            close_now = True
            self._in_short = False
            self._short_be = False

        if state["long_entry"] and not self._in_long:
            close_now = close_now or is_short
            entries.append(OrderSide.BUY)
            self._in_long = True
            self._in_short = False
            self._long_be = False

        if state["long_exit"] and self._in_long and is_long:
            close_now = True
            self._in_long = False
            self._long_be = False

        if state["long_be"] and self._in_long and is_long:
            close_now = True
            self._in_long = False
            self._long_be = False

        self._last_bearish_close = None
        self._execute(entries, close_now, in_position, is_long, is_short, close)

    def _execute(self, entries: list[OrderSide], close_now: bool, in_position: bool,
                 is_long: bool, is_short: bool, price: float) -> None:
        """Execute the bar's net source action with at most one opening order."""
        iid = self.config.instrument_id
        side = entries[0] if len(entries) == 1 else None
        if len(entries) > 1:
            # The source submitted offsetting SELL and BUY orders: the net result is flat.
            close_now = in_position
        if side is not None and not close_now:
            if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
                return  # never add to an open same-side position
        if side is not None and in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(iid, reduce_only=True)
            return
        if close_now and in_position:
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is not None:
            self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._ema1.update_raw(close)
        self._ema2.update_raw(close)
        self._ema3.update_raw(close)
        rsi, self._prev_close = _chebyshev_rsi(close, self._prev_close)
        if rsi is None or not self._ema3.initialized:
            self._prev_close_bar = close
            return None

        ema3 = float(self._ema3.value)
        prev_close_bar = self._prev_close_bar
        self._prev_close_bar = close

        short_entry = short_exit = short_be = False
        long_entry = long_exit = long_be = False

        if trade:
            ob = float(self.config.rsi_overbought)
            os_ = float(self.config.rsi_oversold)
            neutral = float(self.config.rsi_neutral)
            prev_rsi = self._prev_rsi

            short_entry = rsi > ob and not self._in_short
            short_exit = rsi < os_ and self._in_short
            if prev_rsi is not None and prev_rsi <= neutral < rsi and self._in_short:
                short_be = True

            if prev_close_bar is not None and close < ema3 and prev_close_bar >= ema3:
                self._last_bearish_close = close
            lb = self._last_bearish_close
            if lb is not None and close > lb and not self._in_long:
                long_entry = True

            long_exit = rsi > ob and self._in_long
            if prev_rsi is not None and prev_rsi >= neutral > rsi and self._in_long:
                long_be = True

        self._prev_rsi = rsi
        if not trade:
            return None
        return {
            "short_entry": short_entry,
            "short_exit": short_exit,
            "short_be": short_be,
            "long_entry": long_entry,
            "long_exit": long_exit,
            "long_be": long_be,
        }

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self._ema3.reset()
        self._prev_close = None
        self._prev_rsi = None
        self._prev_close_bar = None
        self._last_bearish_close = None
        self._in_short = False
        self._in_long = False
        self._short_be = False
        self._long_be = False
        self._exit_pending = False
        self._deferred_entry = None
