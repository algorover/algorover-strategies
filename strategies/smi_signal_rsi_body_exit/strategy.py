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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _wilder_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


STRATEGY_SLUG = "smi-signal-rsi-body-exit"


class SmiSignalRsiBodyExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    smi_k_length: PositiveInt = 5
    smi_d_length: PositiveInt = 3
    smi_limit: PositiveFloat = 50.0
    fast_rsi_period: PositiveInt = 7
    rsi_oversold: PositiveFloat = 20.0
    rsi_overbought: PositiveFloat = 80.0
    body_sma_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmiSignalRsiBodyExit(Strategy):
    """Noro SMI signal-line + fast RSI with body filter and profit color exit.

    FMZ index 4959 (相对强弱指标的量化交易策略Stochastic-Momentum-Strategy.md).
    Executable Pine: long on ``SMIsignal < -limit`` (bearish + body) OR
    ``fastrsi < 20`` (bearish + body); short on symmetric highs; exit on
    opposing-color bar with body filter (profit only feeds martingale, omitted).
    Uses ``SMIsignal`` (EMA of SMI), not raw SMI — distinct from
    ``smi_rsi_filter`` (raw SMI + bracket SL/TP). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``. Martingale sizing omitted.
    2026-08-20: fixed double-EMA SMI core and color exit (profit gate was
    martingale-only in Pine, not an exit filter).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (one position; Martingale not ported). An opposite signal
    closes the open position reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar's high/low breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing, no entry) until flat with nothing pending;
    a net position without a strategy position record is closed the same way.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SmiSignalRsiBodyExitConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lk = int(config.smi_k_length)
        ld = int(config.smi_d_length)
        self._highs: deque[float] = deque(maxlen=lk + 4)
        self._lows: deque[float] = deque(maxlen=lk + 4)
        self._rdiff: deque[float] = deque(maxlen=ld * 4 + 4)
        self._diff: deque[float] = deque(maxlen=ld * 4 + 4)
        self._smi_values: deque[float] = deque(maxlen=ld + 4)
        self._bodies: deque[float] = deque(maxlen=int(config.body_sma_period) + 2)
        self._prev_close: float | None = None
        self._fast_up: float | None = None
        self._fast_down: float | None = None
        self._smi_signal_ema: float | None = None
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
        state = self._advance(bar, trade=True)
        if state is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        smi_signal, fast_rsi, body_ok, bullish, bearish = state
        lim = float(self.config.smi_limit)
        up1 = smi_signal < -lim and bearish and body_ok
        up2 = fast_rsi < float(self.config.rsi_oversold) and bearish and body_ok
        dn1 = smi_signal > lim and bullish and body_ok
        dn2 = fast_rsi > float(self.config.rsi_overbought) and bullish and body_ok
        want_long = up1 or up2
        want_short = dn1 or dn2
        close = bar.close.as_double()
        color_exit = body_ok and ((is_long and bullish) or (is_short and bearish))
        was_in_position = in_position
        if color_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = is_short = False
        side = None
        if want_long and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                side = OrderSide.BUY
        elif want_short and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                side = OrderSide.SELL
        if side is None:
            return
        if was_in_position:
            # Open the new side only once actually flat (on_position_closed).
            self._deferred_entry = (side, close)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _advance(self, bar: Bar, *, trade: bool):
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        prev_close = self._prev_close
        self._prev_close = c
        self._highs.append(h)
        self._lows.append(l)
        body = abs(c - o)
        self._bodies.append(body)
        if prev_close is not None:
            chg = c - prev_close
            self._fast_up = _wilder_next(self._fast_up, max(chg, 0.0), int(self.config.fast_rsi_period))
            self._fast_down = _wilder_next(self._fast_down, max(-chg, 0.0), int(self.config.fast_rsi_period))
        lk = int(self.config.smi_k_length)
        ld = int(self.config.smi_d_length)
        if len(self._highs) < lk:
            return None
        hh = max(list(self._highs)[-lk:])
        ll = min(list(self._lows)[-lk:])
        self._rdiff.append(c - (hh + ll) / 2.0)
        self._diff.append(hh - ll)
        smi_signal = self._smi_signal()
        if smi_signal is None or self._fast_up is None or self._fast_down is None:
            return None
        if self._fast_down == 0.0:
            fast_rsi = 100.0 if self._fast_up > 0.0 else 0.0
        elif self._fast_up == 0.0:
            fast_rsi = 0.0
        else:
            fast_rsi = 100.0 - (100.0 / (1.0 + self._fast_up / self._fast_down))
        body_period = int(self.config.body_sma_period)
        if len(self._bodies) < body_period:
            return None
        abody = sum(list(self._bodies)[-body_period:]) / body_period
        body_ok = body > abody / 3.0
        if not trade:
            return None
        return smi_signal, fast_rsi, body_ok, c > o, c < o

    def _double_ema(self, values: deque[float], period: int) -> float | None:
        if len(values) < period:
            return None
        inner: float | None = None
        outer: float | None = None
        for value in values:
            inner = _ema_next(inner, value, period)
            outer = _ema_next(outer, inner, period)
        return outer

    def _smi_signal(self) -> float | None:
        ld = int(self.config.smi_d_length)
        if len(self._rdiff) < ld or len(self._diff) < ld:
            return None
        avgrel = self._double_ema(self._rdiff, ld)
        avgdiff = self._double_ema(self._diff, ld)
        if avgrel is None or avgdiff is None:
            return None
        denom = avgdiff / 2.0
        smi = 0.0 if abs(denom) < 1e-12 else (avgrel / denom) * 100.0
        self._smi_values.append(smi)
        self._smi_signal_ema = _ema_next(self._smi_signal_ema, smi, ld)
        return self._smi_signal_ema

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
        self._highs.clear()
        self._lows.clear()
        self._rdiff.clear()
        self._diff.clear()
        self._smi_values.clear()
        self._bodies.clear()
        self._prev_close = None
        self._fast_up = None
        self._fast_down = None
        self._smi_signal_ema = None
        self._exit_pending = False
        self._deferred_entry = None
