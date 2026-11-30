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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smi-ema-breakout-bracket-long"


def _ema_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class SmiEmaBreakoutBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    percent_k_length: PositiveInt = 7
    percent_d_length: PositiveInt = 4
    ema_length: PositiveInt = 67
    take_profit_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 15.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmiEmaBreakoutBracketLong(Strategy):
    """Long-only SMI cross below zero with EMA50 filter and percent take-profit.

    FMZ index 4947 (Pre-Market-Breakout-Trading-Strategy.md). Pine enters long on
    ``crossover(SMI, SMIsignal)`` with ``SMI < 0`` while ``close > EMA50``; exits on
    ``close < EMA50`` and refreshes a ``10%`` limit from average entry. Stock session
    gates (``MarketOpen`` / ``Morning``) are omitted on 24/7 crypto perps. Source
    ``period: 4d`` (unsupported on Binance) → ``3-DAY-LAST-EXTERNAL``; lengths rescaled
    ×4/3 (k 5→7, d 3→4, EMA 50→67). 2026-08-20: nested EMA applied to inner series.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    take-profit is always derived from the actual average entry (restart-safe). The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar low breaches the percentage below the actual average entry, then latches until
    flat with nothing pending; an unexpected short or a position without a strategy record
    is closed the same way. Indicators keep advancing on latch bars.
    """

    def __init__(self, config: SmiEmaBreakoutBracketLongConfig) -> None:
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
        lookback = int(config.percent_k_length)
        self._highs: deque[float] = deque(maxlen=lookback)
        self._lows: deque[float] = deque(maxlen=lookback)
        self._rel_values: deque[float] = deque(maxlen=lookback * 4)
        self._range_values: deque[float] = deque(maxlen=lookback * 4)
        self._smi_signal_ema: float | None = None
        self._prev_smi: float | None = None
        self._prev_signal: float | None = None
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._exit_pending = False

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        stop_hit = in_position and self._stop_hit(bar.low.as_double(), is_long=is_long)
        exiting = False
        if self._exit_pending or stop_hit:
            exiting = self._latch_exit(in_position)
            is_long = False
        elif is_long:
            take_profit = self._take_profit_price()
            if take_profit is not None and high * 100.0 >= take_profit:
                self.close_all_positions(iid, reduce_only=True)
                is_long = False
            elif self._ema.initialized and close < float(self._ema.value):
                self.close_all_positions(iid, reduce_only=True)
                is_long = False

        # Indicators advance on every bar, including bars spent on the exit latch.
        entry_sig = self._advance(bar, trade=True)
        if exiting or self._has_pending() or not entry_sig or is_long:
            return

        if self._ema.initialized and close > float(self._ema.value):
            self._enter(OrderSide.BUY, close)

    def _take_profit_price(self) -> float | None:
        """Take-profit level x100 from the actual average entry (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            return None
        return entry * (100.0 + float(self.config.take_profit_pct))

    def _double_ema(self, values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        inner: float | None = None
        outer: float | None = None
        for value in values:
            inner = _ema_step(inner, value, period)
            outer = _ema_step(outer, inner, period)
        return outer

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._ema.update_raw(close)

        lookback = int(self.config.percent_k_length)
        if len(self._highs) < lookback:
            return False

        hh = max(self._highs)
        ll = min(self._lows)
        span = hh - ll
        rel = close - (hh + ll) / 2.0
        self._rel_values.append(rel)
        self._range_values.append(span)
        smooth = int(self.config.percent_d_length)
        avg_rel = self._double_ema(self._rel_values, smooth)
        avg_span = self._double_ema(self._range_values, smooth)
        if avg_rel is None or avg_span is None:
            return False

        smi = 0.0 if abs(avg_span) < 1e-12 else (avg_rel / (avg_span / 2.0)) * 100.0
        signal = _ema_step(self._smi_signal_ema, smi, smooth)
        self._smi_signal_ema = signal

        entry = False
        if (
            trade
            and self._prev_smi is not None
            and self._prev_signal is not None
            and crossed_over(self._prev_smi, self._prev_signal, smi, signal)
            and smi < 0.0
        ):
            entry = True

        self._prev_smi = smi
        self._prev_signal = signal
        return entry

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return low * 100.0 <= entry * (100.0 - pct)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._rel_values.clear()
        self._range_values.clear()
        self._smi_signal_ema = None
        self._prev_smi = None
        self._prev_signal = None
        self._ema.reset()
        self._exit_pending = False
