from __future__ import annotations

import math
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
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def alma(values: deque[float], *, length: int, offset: float, sigma: float) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    m = offset * (length - 1)
    s = length / sigma
    norm = 0.0
    total = 0.0
    for i in range(length):
        weight = math.exp(-((i - m) ** 2) / (2.0 * s * s))
        norm += weight
        total += window[length - 1 - i] * weight
    if norm <= 0.0:
        return None
    return total / norm


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "gaussian-dpo-alma-revert-flip"


class GaussianDpoAlmaRevertFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    price_length: PositiveInt = 50
    smoothing_length: PositiveInt = 50
    lag_length: PositiveInt = 25
    alma_offset: PositiveFloat = 0.85
    alma_sigma: PositiveFloat = 6.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class GaussianDpoAlmaRevertFlip(Strategy):
    """Gaussian-smoothed detrended oscillator crossover reversal flip.

    FMZ index 3708 (Gaussian-Detrended-Reversion-Trading-Strategy.md). Executable Pine:
    DPO ``close - ema(close, price_length)[barsback]`` with ``barsback = price_length/2+1``;
    ALMA-smooth DPO; long on cross above lag while negative; short on cross below lag
    while positive; exits on opposite cross or zero cross. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Managed ``order_fraction`` replaces Pine percent-of-equity qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (``order_fraction`` of ``initial_capital`` x ``leverage``).
    An opposite signal closes the open position reduce-only first and defers the new entry
    until ``on_position_closed`` proves the account flat with no pending orders; it never
    opens while the opposite position is live. The added ``stop_loss_pct`` loss exit (not
    in the source) closes reduce-only when a completed bar breaches the percentage from the
    actual average entry price, then latches (cancel open orders, keep closing) until flat
    with nothing pending. A net position without a strategy position record (e.g. after a
    restart) is closed through the same latch. Entries fire only on an ALMA/lag cross,
    so a stopped-out position is not re-entered until the next signal.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: GaussianDpoAlmaRevertFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema: float | None = None
        barsback = int(config.price_length) // 2 + 1
        self._ema_history: deque[float] = deque(maxlen=barsback + 1)
        self._dpo_values: deque[float] = deque(maxlen=int(config.smoothing_length))
        lag = int(config.lag_length)
        self._alma_history: deque[float] = deque(maxlen=lag + 2)
        self._prev_alma: float | None = None
        self._prev_lag: float | None = None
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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar.close.as_double(), trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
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
        if signals is None or self._has_pending():
            return
        entry_l, exit_l, entry_s, exit_s = signals
        side = None
        if entry_l and not entry_s:
            side = OrderSide.BUY
        elif entry_s and not entry_l:
            side = OrderSide.SELL
        close_needed = (
            (is_long and (exit_l or side == OrderSide.SELL))
            or (is_short and (exit_s or side == OrderSide.BUY))
        )
        if close_needed:
            # Signal exit and/or flip: close first; any entry opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, close: float, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        period = int(self.config.price_length)
        barsback = period // 2 + 1
        self._ema = ema_next(self._ema, close, period)
        self._ema_history.append(self._ema)

        if len(self._ema_history) <= barsback:
            return None

        lagged_ema = list(self._ema_history)[-1 - barsback]
        dpo = close - lagged_ema
        self._dpo_values.append(dpo)

        alma_val = alma(
            self._dpo_values,
            length=int(self.config.smoothing_length),
            offset=float(self.config.alma_offset),
            sigma=float(self.config.alma_sigma),
        )
        if alma_val is None:
            return None

        lag_len = int(self.config.lag_length)
        lag_val: float | None = None
        if len(self._alma_history) >= lag_len:
            lag_val = list(self._alma_history)[-lag_len]

        entry_l = entry_s = exit_l = exit_s = False
        if trade and lag_val is not None and self._prev_alma is not None and self._prev_lag is not None:
            entry_l = crossed_over(self._prev_alma, self._prev_lag, alma_val, lag_val) and alma_val < 0.0
            exit_l = (
                crossed_under(self._prev_alma, self._prev_lag, alma_val, lag_val)
                or crossed_under(self._prev_alma, 0.0, alma_val, 0.0)
            )
            entry_s = crossed_under(self._prev_alma, self._prev_lag, alma_val, lag_val) and alma_val > 0.0
            exit_s = (
                crossed_over(self._prev_alma, self._prev_lag, alma_val, lag_val)
                or crossed_over(self._prev_alma, 0.0, alma_val, 0.0)
            )

        self._alma_history.append(alma_val)
        self._prev_alma = alma_val
        self._prev_lag = lag_val if lag_val is not None else self._prev_lag

        if lag_val is None:
            return None
        return entry_l, exit_l, entry_s, exit_s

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
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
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
        self._exit_pending = False
        self._deferred_entry = None
        self._ema = None
        self._ema_history.clear()
        self._dpo_values.clear()
        self._alma_history.clear()
        self._prev_alma = None
        self._prev_lag = None
