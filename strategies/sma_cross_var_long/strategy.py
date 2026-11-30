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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-cross-var-long"


class _VarIndex:
    """Pine ``Var_Func``: EMA(src * abs(CMO), length) with rolling up/down sums."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._ema = ExponentialMovingAverage(length)
        self._prev_src: float | None = None
        self._up: deque[float] = deque(maxlen=length)
        self._down: deque[float] = deque(maxlen=length)

    def update(self, src: float) -> float | None:
        if self._prev_src is not None:
            self._up.append(max(src - self._prev_src, 0.0))
            self._down.append(max(self._prev_src - src, 0.0))
        self._prev_src = src
        if len(self._up) < self._length:
            return None
        v_ud = sum(self._up)
        v_dd = sum(self._down)
        denom = v_ud + v_dd
        v_cmo = (v_ud - v_dd) / denom if denom > 0.0 else 0.0
        self._ema.update_raw(src * abs(v_cmo))
        if not self._ema.initialized:
            return None
        return float(self._ema.value)

    def reset(self) -> None:
        self._ema.reset()
        self._prev_src = None
        self._up.clear()
        self._down.clear()


class SmaCrossVarLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 50
    slow_length: PositiveInt = 200
    var_length: PositiveInt = 14
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaCrossVarLong(Strategy):
    """SMA golden cross long with VAR filter and dual exit.

    FMZ index 3159 (Dual-Moving-Average-Volatility-Tracking-Strategy.md). Executable
    Pine: long on ``crossover(fastMA,slowMA)`` with ``close > VAR``; ``strategy.close``
    on bearish cross or ``close < VAR``. Bollinger bands are plot-only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a
    completed bar low breaches the percentage below the actual average entry, then
    latches until flat with nothing pending; an unexpected short is closed.
    """

    def __init__(self, config: SmaCrossVarLongConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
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
        self._fast = SimpleMovingAverage(int(config.fast_length))
        self._slow = SimpleMovingAverage(int(config.slow_length))
        self._var = _VarIndex(int(config.var_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        close = bar.close.as_double()
        long_sig, exit_sig, var_val = self._advance(close)
        if var_val is None:
            return None
        return {"long": long_sig and close > var_val, "short": False,
                "exit_long": exit_sig or close < var_val, "exit_short": False}

    def _advance(self, close: float) -> tuple[bool, bool, float | None]:
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        var_val = self._var.update(close)
        long_sig = exit_sig = False
        if (
            self._fast.initialized
            and self._slow.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            long_sig = prev_fast <= prev_slow and fast_val > slow_val
            exit_sig = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val
        return long_sig, exit_sig, var_val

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
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)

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

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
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
        self._fast.reset()
        self._slow.reset()
        self._var.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._exit_pending = False
        self._deferred_entry = None
