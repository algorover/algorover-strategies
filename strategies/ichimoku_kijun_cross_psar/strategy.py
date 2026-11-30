from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ichimoku-kijun-cross-psar"


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _ParabolicSar:
    """Pine ``sar(start, inc, max)`` on bar high/low."""

    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._inc = increment
        self._max = maximum
        self.value: float | None = None
        self._bull = True
        self._af = start
        self._ep = 0.0
        self._prev_high = 0.0
        self._prev_low = 0.0
        self._ready = False

    def update(self, high: float, low: float) -> float | None:
        if not self._ready:
            self._prev_high = high
            self._prev_low = low
            self.value = low
            self._ep = high
            self._ready = True
            return self.value
        assert self.value is not None
        sar = self.value
        if self._bull:
            sar = sar + self._af * (self._ep - sar)
            sar = min(sar, self._prev_low, low)
            if low < sar:
                self._bull = False
                sar = self._ep
                self._ep = low
                self._af = self._start
            elif high > self._ep:
                self._ep = high
                self._af = min(self._af + self._inc, self._max)
        else:
            sar = sar + self._af * (self._ep - sar)
            sar = max(sar, self._prev_high, high)
            if high > sar:
                self._bull = True
                sar = self._ep
                self._ep = high
                self._af = self._start
            elif low < self._ep:
                self._ep = low
                self._af = min(self._af + self._inc, self._max)
        self.value = sar
        self._prev_high = high
        self._prev_low = low
        return self.value

    def reset(self) -> None:
        self.value = None
        self._bull = True
        self._af = self._start
        self._ep = 0.0
        self._ready = False


class IchimokuKijunCrossPsarConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    cloud_displacement: PositiveInt = 26
    use_psar_trail: bool = True
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.45


class IchimokuKijunCrossPsar(Strategy):
    """Kijun cross with displaced cloud filter and Parabolic SAR trail.

    FMZ index 2965 — Ichimoku-Cloud-Day-Trading-Strategy.md. Long on
    ``crossover(close, kijun)`` with close above lagged span B, span A above B,
    and optional close>PSAR; short is symmetric. ``strategy.exit`` trails at PSAR
    when enabled. Article intraday timeframe mapped to 1-hour bars.
    PSAR stop checked on bar close (Pine ``strategy.exit`` stop is intrabar).
    No pyramiding (Pine ``pyramiding=3``).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal (or an opposite signal on the bar a PSAR
    trail closes the position) closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed bar
    breaches the percentage from the actual average entry price, then latches (cancel open
    orders, keep closing) until flat with nothing pending.

    Changelog:
    - 2026-09-26: Strategy Refactor V3 managed sizing (notional_fraction of account balance ->
      order_fraction of initial_capital x leverage), close-then-open reversal,
      stop_loss_pct loss exit and exit latch.
    - 2026-08-12: ``crossover/crossunder(close, kijun)`` now compares prior close
      to prior kijun (not current kijun).
    """

    def __init__(self, config: IchimokuKijunCrossPsarConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._conversion = _DonchianMid(int(config.conversion_period))
        self._base = _DonchianMid(int(config.base_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        self._psar = _ParabolicSar(
            float(config.psar_start),
            float(config.psar_increment),
            float(config.psar_maximum),
        )
        lag = int(config.cloud_displacement)
        self._senkou_a_hist: deque[float] = deque(maxlen=lag + 1)
        self._senkou_b_hist: deque[float] = deque(maxlen=lag + 1)
        self._prev_close: float | None = None
        self._prev_kijun: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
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
            is_long = is_short = False
        if state is None or self._has_pending():
            return
        close, kijun, span_a, span_b, psar, prev_close, prev_kijun = state
        cross_up = prev_close <= prev_kijun and close > kijun
        cross_dn = prev_close >= prev_kijun and close < kijun
        psar_ok = not self.config.use_psar_trail or psar is not None
        buy = (
            close > span_b
            and span_a > span_b
            and cross_up
            and psar_ok
            and (not self.config.use_psar_trail or (psar is not None and close > psar))
        )
        sell = (
            close < span_a
            and span_a < span_b
            and cross_dn
            and psar_ok
            and (not self.config.use_psar_trail or (psar is not None and close < psar))
        )
        closing = False
        if is_long and self.config.use_psar_trail and psar is not None and close <= psar:
            closing = True
            is_long = False
        elif is_short and self.config.use_psar_trail and psar is not None and close >= psar:
            closing = True
            is_short = False
        target: OrderSide | None = None
        if buy and self.config.allow_long:
            if is_short:
                closing = True
            if not is_long:
                target = OrderSide.BUY
        elif sell and self.config.allow_short:
            if is_long:
                closing = True
            if not is_short:
                target = OrderSide.SELL
        if closing:
            # Close first; any new entry opens only once actually flat (on_position_closed).
            self._deferred_entry = (target, close) if target is not None else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if target is not None:
            self._enter(target, close)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry; also rebuilds the stop after restart."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(
        self, bar: Bar
    ) -> tuple[float, float, float, float, float | None, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_kijun = self._prev_kijun
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._senkou_b.update(high, low)
        psar = self._psar.update(high, low)
        if (
            not self._conversion.initialized
            or not self._base.initialized
            or not self._senkou_b.initialized
            or prev_close is None
            or prev_kijun is None
        ):
            self._prev_close = close
            self._prev_kijun = self._base.value if self._base.initialized else None
            return None
        conv = self._conversion.value
        base = self._base.value
        senkou_b = self._senkou_b.value
        assert conv is not None and base is not None and senkou_b is not None
        senkou_a = (conv + base) / 2.0
        self._senkou_a_hist.append(senkou_a)
        self._senkou_b_hist.append(senkou_b)
        if len(self._senkou_a_hist) < self._senkou_a_hist.maxlen:
            self._prev_close = close
            self._prev_kijun = base
            return None
        span_a = self._senkou_a_hist[0]
        span_b = self._senkou_b_hist[0]
        kijun = base
        self._prev_close = close
        self._prev_kijun = kijun
        return close, kijun, span_a, span_b, psar, prev_close, prev_kijun

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._conversion.reset()
        self._base.reset()
        self._senkou_b.reset()
        self._psar.reset()
        self._senkou_a_hist.clear()
        self._senkou_b_hist.clear()
        self._prev_close = None
        self._prev_kijun = None
        self._exit_pending = False
        self._deferred_entry = None
