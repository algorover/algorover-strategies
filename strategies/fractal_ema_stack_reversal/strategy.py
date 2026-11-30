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


STRATEGY_SLUG = "fractal-ema-stack-reversal"


def _up_fractal(highs: list[float], n: int) -> bool:
    center = len(highs) - 1 - n
    if center < n or center + n >= len(highs):
        return False
    center_high = highs[center]
    return all(highs[center - i] < center_high for i in range(1, n + 1)) and all(
        highs[center + i] < center_high for i in range(1, n + 1)
    )


def _down_fractal(lows: list[float], n: int) -> bool:
    center = len(lows) - 1 - n
    if center < n or center + n >= len(lows):
        return False
    center_low = lows[center]
    left_ok = all(lows[center - i] > center_low for i in range(1, n + 1))
    right_ok = all(lows[center + i] > center_low for i in range(1, n + 1))
    return left_ok and right_ok


class FractalEmaStackReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fractal_period: PositiveInt = 2
    ema1_length: PositiveInt = 10
    ema2_length: PositiveInt = 20
    ema3_length: PositiveInt = 100
    take_profit_pct: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 2.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FractalEmaStackReversal(Strategy):
    """Fractal reversal with inverted EMA-stack entry mapping and percent brackets.

    FMZ index 3000 (基于交易量平均价和Stairstep-EMA-的策略Volume-Price-Trend-Reversal-Forex-Trading-Strategy-Based-on-Stairstep-EMA.md).
    Executable Pine names ``long``/``short`` conditions but wires ``strategy.entry`` inversely:
    long when bearish EMA stack + down fractal; short when bullish stack + up fractal. EMAs use
    hl2 source. Forex 250-pip TP/SL (25*10) becomes percent brackets on perpetuals
    (``take_profit_pct`` / ``stop_loss_pct``). Fractal logic uses strict n-bar wings; 15m/1h
    forex source mapped to 1-hour bars.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Brackets are measured from the actual average entry price
    (``avg_px_open``) on completed bars, so they are rebuilt after a restart; a stop hit (or a
    net position without a strategy position record) cancels open orders and latches
    reduce-only closing until flat with nothing pending. A reversal closes the open position
    reduce-only first and defers the new entry until ``on_position_closed`` proves the
    account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, brackets anchored to
    avg_px_open, close-then-open reversal, exit latch; no same-bar entry after a bracket exit.
    """

    def __init__(self, config: FractalEmaStackReversalConfig) -> None:
        super().__init__(config)
        if not (config.ema1_length < config.ema2_length < config.ema3_length):
            raise ValueError("ema lengths must be strictly increasing")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if not 0.1 <= config.take_profit_pct < 100:
            raise ValueError("take_profit_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema1 = ExponentialMovingAverage(int(config.ema1_length))
        self._ema2 = ExponentialMovingAverage(int(config.ema2_length))
        self._ema3 = ExponentialMovingAverage(int(config.ema3_length))
        self._highs: deque[float] = deque()
        self._lows: deque[float] = deque()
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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._update_indicators(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if in_position and self._take_profit_hit(high, low, is_long=is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            return

        signal = self._signal()
        if signal == OrderSide.BUY and not is_long:
            side = OrderSide.BUY
        elif signal == OrderSide.SELL and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _signal(self) -> OrderSide | None:
        """Inverted Pine wiring: bearish stack + down fractal buys, bullish + up sells."""
        ema_state = self._ema_state()
        if ema_state is None:
            return None
        n = int(self.config.fractal_period)
        highs = list(self._highs)
        lows = list(self._lows)
        up_fractal = _up_fractal(highs, n) if len(highs) > 2 * n else False
        down_fractal = _down_fractal(lows, n) if len(lows) > 2 * n else False
        if ema_state["e1"] < ema_state["e2"] < ema_state["e3"] and down_fractal:
            return OrderSide.BUY
        if ema_state["e1"] > ema_state["e2"] > ema_state["e3"] and up_fractal:
            return OrderSide.SELL
        return None

    def _take_profit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent take-profit from the actual average entry price (completed bar)."""
        entry = self._entry_price()
        if entry is None:
            return False
        tp = float(self.config.take_profit_pct)
        if is_long:
            return high * 100.0 >= entry * (100.0 + tp)
        return low * 100.0 <= entry * (100.0 - tp)

    def _ema_state(self) -> dict[str, float] | None:
        if not (self._ema1.initialized and self._ema2.initialized and self._ema3.initialized):
            return None
        return {
            "e1": float(self._ema1.value),
            "e2": float(self._ema2.value),
            "e3": float(self._ema3.value),
        }

    def _update_indicators(self, bar: Bar) -> None:
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._ema1.update_raw(hl2)
        self._ema2.update_raw(hl2)
        self._ema3.update_raw(hl2)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        max_len = 2 * int(self.config.fractal_period) + 5
        while len(self._highs) > max_len:
            self._highs.popleft()
        while len(self._lows) > max_len:
            self._lows.popleft()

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

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry price (completed bar)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl)
        return high * 100.0 >= entry * (100.0 + sl)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._highs.clear()
        self._lows.clear()
        self._exit_pending = False
        self._deferred_entry = None
