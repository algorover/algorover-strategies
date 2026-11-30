from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def swma(values: list[float]) -> float | None:
    """Pine SWMA over last 4 samples: (x3 + 2*x2 + 2*x1 + x0) / 6."""
    if len(values) < 4:
        return None
    a, b, c, d = values[-4:]
    return (a + 2.0 * b + 2.0 * c + d) / 6.0


STRATEGY_SLUG = "stoch-rsi-rvi"


class StochRsiRviConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """StochRSI zone plus RVI signal-line confirmation with flip state machine."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 14
    stoch_period: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 30.0
    overbought: PositiveFloat = 70.0
    rvi_period: PositiveInt = 5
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


class StochRsiRvi(Strategy):
    """Port of FMZ Stochastic RSI Strategy for Cryptocurrency Trading.

    Up/Dn states combine StochRSI K/D polarity in zones with RVI crossing its
    SWMA signal. Flip timestamps are approximated with bar indexes. Percent
    SL/TP added because the source had none.

    2026-08-11: fixed a 1-bar lag in the RVI signal line — ``sig`` was
    computed from ``_rvi_hist`` before the current bar's ``rvi`` had been
    appended, so it always matched the *previous* bar's signal value rather
    than the current one. Also fixed the RSI ``ma_type`` default (EMA
    instead of Pine's Wilder-smoothed ``rsi()``). The Up/Dn crossover state
    machine itself was re-verified against the source and is correct.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exposure gate; the percent
    stop is checked from the actual average entry on the completed-bar close with an exit latch;
    signal reversals close reduce-only first and open only once flat with nothing pending.
    """

    def __init__(self, config: StochRsiRviConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        hist = config.stoch_period + config.smooth_k + config.smooth_d + 5
        self._rsi_hist: deque[float] = deque(maxlen=hist)
        self._k_raw: deque[float] = deque(maxlen=config.smooth_k)
        self._k_hist: deque[float] = deque(maxlen=config.smooth_d + 2)
        self._co: deque[float] = deque(maxlen=config.rvi_period + 8)
        self._hl: deque[float] = deque(maxlen=config.rvi_period + 8)
        self._swma_co: deque[float] = deque(maxlen=config.rvi_period + 4)
        self._swma_hl: deque[float] = deque(maxlen=config.rvi_period + 4)
        self._rvi_hist: deque[float] = deque(maxlen=8)
        self._bar_i = 0
        self._prev_up = False
        self._prev_dn = False
        self._prev_rvi: float | None = None
        self._prev_sig: float | None = None
        self._last_long_i = -1
        self._last_short_i = -1
        self._prev_last_long = -1
        self._prev_last_short = -1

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
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        signal = self._update(bar)
        if self._risk_exit(bar):
            return
        if signal is None or self._has_pending():
            return
        long_signal, short_signal = signal
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            entry = self._average_entry()
            if entry is None:
                return
            tp = float(self.config.take_profit_pct) / 100.0
            if is_long:
                hit = close >= entry * (1.0 + tp) or short_signal
            else:
                hit = close <= entry * (1.0 - tp) or long_signal
            if not hit:
                return
            # Opposite signal: close reduce-only first, open the new side only once flat.
            if is_long and short_signal and self.config.allow_short:
                self._reverse_to(OrderSide.SELL, close)
            elif is_short and long_signal and self.config.allow_long:
                self._reverse_to(OrderSide.BUY, close)
            else:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        if self.config.allow_long and long_signal:
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and short_signal:
            self._enter(OrderSide.SELL, close)

    def _update(self, bar: Bar) -> tuple[bool, bool] | None:
        self._bar_i += 1
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        self.rsi.update_raw(c)
        if self.rsi.initialized:
            self._rsi_hist.append(self.rsi.value)
            raw = self._raw_stoch()
            if raw is not None:
                self._k_raw.append(raw)
        k = self._smooth_k()
        d = self._smooth_d(k)
        self._co.append(c - o)
        self._hl.append(h - l)
        sco = swma(list(self._co))
        shl = swma(list(self._hl))
        if sco is not None:
            self._swma_co.append(sco)
        if shl is not None:
            self._swma_hl.append(shl)
        rvi = self._rvi()
        if rvi is not None:
            self._rvi_hist.append(rvi)
        sig = swma(list(self._rvi_hist)) if len(self._rvi_hist) >= 4 else None
        if k is None or d is None or rvi is None or sig is None:
            return None
        prev_rvi, prev_sig = self._prev_rvi, self._prev_sig
        up = (
            k >= d
            and k < float(self.config.oversold)
            and prev_rvi is not None
            and prev_sig is not None
            and rvi >= sig
            and prev_rvi <= prev_sig
        )
        dn = (
            k <= d
            and k > float(self.config.overbought)
            and prev_rvi is not None
            and prev_sig is not None
            and rvi <= sig
            and prev_rvi >= prev_sig
        )
        # Pine bool crossover(Up, Dn) / crossunder(Up, Dn)
        pu, pd = int(self._prev_up), int(self._prev_dn)
        u, d = int(up), int(dn)
        long_pulse = pu <= pd and u > d
        short_pulse = pu >= pd and u < d
        prev_ll, prev_ls = self._last_long_i, self._last_short_i
        if long_pulse:
            self._last_long_i = self._bar_i
        if short_pulse:
            self._last_short_i = self._bar_i
        # crossover(last_long, last_short) on bar indexes
        long_signal = prev_ll <= prev_ls and self._last_long_i > self._last_short_i
        short_signal = prev_ls <= prev_ll and self._last_short_i > self._last_long_i
        self._prev_up, self._prev_dn = up, dn
        self._prev_rvi, self._prev_sig = rvi, sig
        return long_signal, short_signal

    def _raw_stoch(self) -> float | None:
        period = self.config.stoch_period
        if len(self._rsi_hist) < period:
            return None
        window = list(self._rsi_hist)[-period:]
        lo, hi = min(window), max(window)
        if hi <= lo:
            return 50.0
        return 100.0 * (window[-1] - lo) / (hi - lo)

    def _smooth_k(self) -> float | None:
        if len(self._k_raw) < self.config.smooth_k:
            return None
        vals = list(self._k_raw)[-self.config.smooth_k :]
        k = sum(vals) / len(vals)
        self._k_hist.append(k)
        return k

    def _smooth_d(self, k: float | None) -> float | None:
        if k is None or len(self._k_hist) < self.config.smooth_d:
            return None
        vals = list(self._k_hist)[-self.config.smooth_d :]
        return sum(vals) / len(vals)

    def _rvi(self) -> float | None:
        p = self.config.rvi_period
        if len(self._swma_co) < p or len(self._swma_hl) < p:
            return None
        num = sum(list(self._swma_co)[-p:])
        den = sum(list(self._swma_hl)[-p:])
        if abs(den) < 1e-12:
            return 0.0
        return num / den

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(bar.close.as_double(), bar.close.as_double(), is_long=is_long)
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse_to(self, side: OrderSide, price: float, *, closing: bool = False) -> None:
        """Open from flat, or close the opposite position first and open once flat."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not closing and (
            (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short)
        ):
            return
        if is_long or is_short:
            # Close reduce-only first; the new side opens only once flat with nothing pending.
            self._deferred_entry = (side, price)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self.rsi.reset()
        self._rsi_hist.clear()
        self._k_raw.clear()
        self._k_hist.clear()
        self._co.clear()
        self._hl.clear()
        self._swma_co.clear()
        self._swma_hl.clear()
        self._rvi_hist.clear()
        self._bar_i = 0
        self._prev_up = self._prev_dn = False
        self._prev_rvi = self._prev_sig = None
        self._last_long_i = self._last_short_i = -1
