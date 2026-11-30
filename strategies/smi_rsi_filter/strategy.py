from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smi-rsi-filter"


class SmiRsiFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Noro-style SMI / fast RSI with candle body and color filters."""

    instrument_id: InstrumentId
    bar_type: BarType
    smi_length: PositiveInt = 2
    smi_smooth: PositiveInt = 2
    smi_limit: PositiveFloat = 50.0
    rsi_period: PositiveInt = 2
    rsi_limit: PositiveFloat = 10.0
    body_sma_period: PositiveInt = 10
    require_both: bool = False
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 4.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmiRsiFilter(Strategy):
    """Port of FMZ Stochastic Momentum Index and RSI quant strategy.

    OR-mode (default): enter on SMI extreme or fast RSI extreme with opposing
    candle color and body filter. AND-mode when ``require_both``. Exit on
    color flip with body filter, plus percent SL/TP. Martingale sizing omitted.

    2026-08-11: fixed ``RelativeStrengthIndex`` being left at its
    NautilusTrader default (EMA-style smoothing) while Pine's ``rma()``-based
    fast RSI is Wilder-smoothed; now passes ``ma_type=MovingAverageType.
    WILDER`` explicitly. The ``usesmi``/``usersi``/``usecol``/``usebod``
    toggles from the source are hardcoded enabled here (their source
    defaults are also all enabled, so behaviour is unaffected).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (one position; the source Martingale is not ported). An
    opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders. The
    ``stop_loss_pct`` exit (bar close versus the actual average entry price) and a net
    position without a strategy position record close reduce-only through a persistent
    latch (cancel open orders, keep closing, no entry) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop exit latch.
    """

    def __init__(self, config: SmiRsiFilterConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        need = max(config.smi_length, config.smi_smooth) + 8
        self._closes: deque[float] = deque(maxlen=need + 5)
        self._highs: deque[float] = deque(maxlen=need + 5)
        self._lows: deque[float] = deque(maxlen=need + 5)
        self._bodies: deque[float] = deque(maxlen=config.body_sma_period + 2)
        self._rdiff: deque[float] = deque(maxlen=config.smi_smooth * 2 + 4)
        self._diff: deque[float] = deque(maxlen=config.smi_smooth * 2 + 4)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._update(bar)
        if state is None:
            return
        close = bar.close.as_double()
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        entry = self._average_entry() if in_position else None
        sl = float(self.config.stop_loss_pct)
        stop_hit = in_position and (
            entry is None
            or entry <= 0.0
            or (is_long and close * 100.0 <= entry * (100.0 - sl))
            or (is_short and close * 100.0 >= entry * (100.0 + sl))
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        smi, rsi, body_ok, bullish, bearish = state
        lim_s = float(self.config.smi_limit)
        lim_r = float(self.config.rsi_limit)
        up1 = smi < -lim_s and bearish and body_ok
        up2 = rsi < lim_r and bearish and body_ok
        dn1 = smi > lim_s and bullish and body_ok
        dn2 = rsi > (100.0 - lim_r) and bullish and body_ok
        if self.config.require_both:
            want_long, want_short = up1 and up2, dn1 and dn2
        else:
            want_long, want_short = up1 or up2, dn1 or dn2
        if in_position:
            tp = float(self.config.take_profit_pct)
            color_exit = (is_long and bullish and body_ok) or (is_short and bearish and body_ok)
            if is_long:
                hit = close * 100.0 >= entry * (100.0 + tp) or color_exit or want_short
            else:
                hit = close * 100.0 <= entry * (100.0 - tp) or color_exit or want_long
            if hit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                # Open the opposite side only once actually flat (on_position_closed).
                if want_long and self.config.allow_long and is_short:
                    self._deferred_entry = (OrderSide.BUY, close)
                elif want_short and self.config.allow_short and is_long:
                    self._deferred_entry = (OrderSide.SELL, close)
            return
        if self.config.allow_long and want_long:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and want_short:
            self._enter(OrderSide.SELL, close)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update(self, bar: Bar):
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self._closes.append(c)
        self._highs.append(h)
        self._lows.append(l)
        body = abs(c - o)
        self._bodies.append(body)
        self.rsi.update_raw(c)
        if len(self._closes) < self.config.smi_length + 1:
            return None
        hh = max(list(self._highs)[-self.config.smi_length :])
        ll = min(list(self._lows)[-self.config.smi_length :])
        rdiff = c - (hh + ll) / 2.0
        diff = hh - ll
        self._rdiff.append(rdiff)
        self._diff.append(diff)
        smi = self._smi()
        if smi is None or not self.rsi.initialized:
            return None
        if len(self._bodies) < self.config.body_sma_period:
            return None
        abody = sum(list(self._bodies)[-self.config.body_sma_period :]) / self.config.body_sma_period
        body_ok = body > abody / 3.0
        return smi, self.rsi.value, body_ok, c > o, c < o

    def _smi(self) -> float | None:
        b = self.config.smi_smooth
        need = b * 2
        if len(self._rdiff) < need or len(self._diff) < need:
            return None

        def double_sma(values: deque[float]) -> float | None:
            if len(values) < need:
                return None
            first = []
            seq = list(values)
            for i in range(b - 1, len(seq)):
                window = seq[i - b + 1 : i + 1]
                first.append(sum(window) / b)
            if len(first) < b:
                return None
            second = first[-b:]
            return sum(second) / b

        avgrel = double_sma(self._rdiff)
        avgdiff = double_sma(self._diff)
        if avgrel is None or avgdiff is None:
            return None
        denom = avgdiff / 2.0
        if abs(denom) < 1e-12:
            return 0.0
        return (avgrel / denom) * 100.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._bodies.clear()
        self._rdiff.clear()
        self._diff.clear()
        self._exit_pending = False
        self._deferred_entry = None
