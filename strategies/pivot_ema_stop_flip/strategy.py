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


STRATEGY_SLUG = "pivot-ema-stop-flip"


class _PivotEmaStopState:
    """Pine ``pivothigh/pivotlow`` with ``last_sh`` / ``last_sl`` tracking."""

    def __init__(self, left: int, right: int) -> None:
        self._left = left
        self._right = right
        self._window = left + right + 1
        self._highs: deque[float] = deque(maxlen=self._window)
        self._lows: deque[float] = deque(maxlen=self._window)
        self.last_sh: float | None = None
        self.last_sl: float | None = None
        self._prev_sh_raw: float | None = None
        self._prev_sl_raw: float | None = None

    def update(self, high: float, low: float) -> dict[str, bool | float | None]:
        self._highs.append(high)
        self._lows.append(low)
        sh_raw: float | None = None
        sl_raw: float | None = None
        if len(self._highs) >= self._window:
            highs = list(self._highs)
            lows = list(self._lows)
            center = self._left
            if highs[center] >= max(highs[:center] + highs[center + 1 :]):
                sh_raw = highs[center]
            if lows[center] <= min(lows[:center] + lows[center + 1 :]):
                sl_raw = lows[center]

        if sh_raw is not None:
            self.last_sh = sh_raw
        if sl_raw is not None:
            self.last_sl = sl_raw

        exit_long = (
            sl_raw is not None
            and self._prev_sh_raw is not None
            and sl_raw < self._prev_sh_raw
        )
        exit_short = (
            sh_raw is not None
            and self._prev_sl_raw is not None
            and sh_raw > self._prev_sl_raw
        )

        self._prev_sh_raw = sh_raw
        self._prev_sl_raw = sl_raw

        return {
            "sh_raw": sh_raw,
            "sl_raw": sl_raw,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.last_sh = None
        self.last_sl = None
        self._prev_sh_raw = None
        self._prev_sl_raw = None


class PivotEmaStopFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 1
    pivot_right: PositiveInt = 1
    ema_period: PositiveInt = 55
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PivotEmaStopFlip(Strategy):
    """Pivot swing stop entries with EMA filter and opposite-pivot stop exits.

    FMZ index 4659 (摆动点突破交易策略Swing-Points-Breakout-Trading-Strategy.md).
    Executable Pine: long on ``pivothigh`` confirmation when ``high > ema(55)`` with
    buy-stop at ``last_sh``; short on ``pivotlow`` when ``close < ema`` with sell-stop
    at ``last_sl``; refresh exit stops when opposite pivot crosses prior pivot level.
    Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Stop orders approximated at bar
    close on level touch.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position (or on the bar of a pivot
    stop exit) closes reduce-only first; the entry opens only in ``on_position_closed``
    once flat with nothing pending. Entries are gated on the position held at the bar
    start, as in the source order; long and short triggers on one bar reverse an open
    position and open nothing when flat (the source's net result). The pivot exit stop is armed only after an opposite
    pivot cross, so ``stop_loss_pct`` closes when a completed bar breaches that distance
    from the actual average entry (also after a restart); a net position without a
    strategy position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: PivotEmaStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._pivots = _PivotEmaStopState(int(config.pivot_left), int(config.pivot_right))
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._stop_price = 0.0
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

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(high, low, is_long=is_long)
        if self._exit_pending or risk_hit:
            self._stop_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if state is None or self._has_pending():
            return
        was_long, was_short = is_long, is_short

        ema_val = state["ema"]
        need_close = False
        if self._stop_price > 0.0:
            if (is_long and low <= self._stop_price) or (is_short and high >= self._stop_price):
                need_close = True
                self._stop_price = 0.0
                is_long = is_short = False

        sh_raw = state["sh_raw"]
        sl_raw = state["sl_raw"]
        last_sh = self._pivots.last_sh
        last_sl = self._pivots.last_sl

        if state["exit_long"] and is_long and last_sl is not None:
            self._stop_price = last_sl
        if state["exit_short"] and is_short and last_sh is not None:
            self._stop_price = last_sh

        long_signal = sh_raw is not None and high > ema_val
        short_signal = sl_raw is not None and close < ema_val
        go_long = long_signal and last_sh is not None and high >= last_sh
        go_short = short_signal and last_sl is not None and low <= last_sl

        side = None
        if go_long and go_short:
            # Source net result of both triggers: reverse an open position, nothing when flat.
            side = OrderSide.SELL if was_long else OrderSide.BUY if was_short else None
        elif go_long and not was_long:
            side = OrderSide.BUY
        elif go_short and not was_short:
            side = OrderSide.SELL
        if side is not None:
            self._stop_price = 0.0
        if side is None:
            if need_close:
                self.close_all_positions(trade_id, reduce_only=True)
        elif in_position:
            # Close first; the entry opens only once the account is flat.
            self._flip(side, close)
        else:
            self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        pivot_state = self._pivots.update(high, low)
        if not self._ema.initialized:
            return None
        if not trade:
            return None
        return {
            "ema": float(self._ema.value),
            "sh_raw": pivot_state["sh_raw"],
            "sl_raw": pivot_state["sl_raw"],
            "exit_long": pivot_state["exit_long"],
            "exit_short": pivot_state["exit_short"],
        }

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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the open position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pivots.reset()
        self._ema.reset()
        self._stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
