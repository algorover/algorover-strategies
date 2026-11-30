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


STRATEGY_SLUG = "stoch-ott-cross-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _pine_stoch(high: float, low: float, close: float, highs: deque[float], lows: deque[float], closes: deque[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    hh = max(list(highs)[-length:])
    ll = min(list(lows)[-length:])
    if hh == ll:
        return 50.0
    return 100.0 * (close - ll) / (hh - ll)


def _var_func(src: float, prev_src: float | None, prev_var: float | None, length: int, vud: deque[float], vdd: deque[float]) -> float:
    vud1 = src - prev_src if prev_src is not None and src > prev_src else 0.0
    vdd1 = prev_src - src if prev_src is not None and src < prev_src else 0.0
    vud.append(vud1)
    vdd.append(vdd1)
    if len(vud) > 9:
        vud.popleft()
        vdd.popleft()
    vud_sum = sum(vud)
    vdd_sum = sum(vdd)
    denom = vud_sum + vdd_sum
    vcmo = 0.0 if denom == 0.0 else (vud_sum - vdd_sum) / denom
    valpha = 2.0 / (length + 1.0)
    if prev_var is None:
        return valpha * abs(vcmo) * src
    return valpha * abs(vcmo) * src + (1.0 - valpha * abs(vcmo)) * prev_var


class StochOttCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 250
    stoch_smooth: PositiveInt = 50
    ott_length: PositiveInt = 3
    ott_percent: PositiveFloat = 0.618
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochOttCrossFlip(Strategy):
    """Smoothed stochastic VAR-OTT crossover flip.

    FMZ index 4997 (移动均线趋势跟踪优化策略Quant-Lights-Moving-Average-Trend-Tracking-Optimization-Strategy.md).
    Pine smooths ``stoch(close, high, low, periodK)`` with VAR(``smoothK``), shifts by
    +1000, then crosses ``OTT[2]``. Date-window inputs omitted. Source ``period: 3m`` →
    ``3-MINUTE-LAST-EXTERNAL``. Changelog 2026-08-20: initial port.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low (long) / high (short) breaches the percentage from the actual
    average entry (``avg_px_open``), then latches (cancel open orders, keep closing)
    until flat with nothing pending; a position without a strategy record is closed the
    same way. A flip closes first and opens the new side only after
    ``on_position_closed`` proves the account flat with nothing pending.
    """

    def __init__(self, config: StochOttCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        stoch_len = int(config.stoch_length)
        self._highs: deque[float] = deque(maxlen=stoch_len + 2)
        self._lows: deque[float] = deque(maxlen=stoch_len + 2)
        self._closes: deque[float] = deque(maxlen=stoch_len + 2)
        self._stoch_vud: deque[float] = deque(maxlen=9)
        self._stoch_vdd: deque[float] = deque(maxlen=9)
        self._ott_vud: deque[float] = deque(maxlen=9)
        self._ott_vdd: deque[float] = deque(maxlen=9)
        self._prev_stoch_src: float | None = None
        self._prev_ott_src: float | None = None
        self._k_var: float | None = None
        self._ott_mavg: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._dir = 1
        self._ott_history: deque[float] = deque(maxlen=3)
        self._prev_src: float | None = None
        self._prev_ott_delayed: float | None = None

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        if long_sig and not is_long:
            self._stage(OrderSide.BUY, close)
        elif short_sig and not is_short:
            self._stage(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        long_sig = short_sig = False
        raw_k = _pine_stoch(
            high,
            low,
            close,
            self._highs,
            self._lows,
            self._closes,
            int(self.config.stoch_length),
        )
        if raw_k is not None:
            self._k_var = _var_func(
                raw_k,
                self._prev_stoch_src,
                self._k_var,
                int(self.config.stoch_smooth),
                self._stoch_vud,
                self._stoch_vdd,
            )
            self._prev_stoch_src = raw_k
        if self._k_var is not None:
            src = self._k_var + 1000.0
            self._ott_mavg = _var_func(
                src,
                self._prev_ott_src,
                self._ott_mavg,
                int(self.config.ott_length),
                self._ott_vud,
                self._ott_vdd,
            )
            self._prev_ott_src = src
            if self._ott_mavg is not None:
                mavg = self._ott_mavg
                pct = float(self.config.ott_percent)
                fark = mavg * pct * 0.01
                long_stop = mavg - fark
                long_stop_prev = self._long_stop if self._long_stop is not None else long_stop
                if mavg > long_stop_prev:
                    long_stop = max(long_stop, long_stop_prev)
                short_stop = mavg + fark
                short_stop_prev = self._short_stop if self._short_stop is not None else short_stop
                if mavg < short_stop_prev:
                    short_stop = min(short_stop, short_stop_prev)
                direction = self._dir
                if direction == -1 and mavg > short_stop_prev:
                    direction = 1
                elif direction == 1 and mavg < long_stop_prev:
                    direction = -1
                mt = long_stop if direction == 1 else short_stop
                ott = mt * (200.0 + pct) / 200.0 if mavg > mt else mt * (200.0 - pct) / 200.0
                self._long_stop = long_stop
                self._short_stop = short_stop
                self._dir = direction
                self._ott_history.append(ott)
                if len(self._ott_history) == 3 and trade:
                    ott_delayed = self._ott_history[0]
                    if self._prev_src is not None and self._prev_ott_delayed is not None:
                        long_sig = _crossed_over(
                            self._prev_src,
                            self._prev_ott_delayed,
                            src,
                            ott_delayed,
                        )
                        short_sig = _crossed_under(
                            self._prev_src,
                            self._prev_ott_delayed,
                            src,
                            ott_delayed,
                        )
                    self._prev_ott_delayed = ott_delayed
                self._prev_src = src
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _stage(self, side: OrderSide, *args) -> None:
        """Open only when flat with nothing pending; otherwise close first and defer."""
        if self._is_flat() and not self._has_pending():
            self._enter(side, *args)
            return
        self._deferred_entry = (side, *args)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._stoch_vud.clear()
        self._stoch_vdd.clear()
        self._ott_vud.clear()
        self._ott_vdd.clear()
        self._prev_stoch_src = None
        self._prev_ott_src = None
        self._k_var = None
        self._ott_mavg = None
        self._long_stop = None
        self._short_stop = None
        self._dir = 1
        self._ott_history.clear()
        self._prev_src = None
        self._prev_ott_delayed = None
        self._exit_pending = False
        self._deferred_entry = None
