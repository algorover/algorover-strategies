from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma10-50-rsi-trail-long"


class Sma1050RsiTrailLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 10
    mid_length: PositiveInt = 20
    slow_length: PositiveInt = 50
    filter_length: PositiveInt = 100
    rsi_length: PositiveInt = 14
    rsi_min: PositiveFloat = 30.0
    pre_profit_stop_pct: PositiveFloat = 5.0
    profit_arm_pct: PositiveFloat = 20.0
    trail_loss_pct: PositiveFloat = 0.1
    warmup_days: PositiveInt = 260
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma1050RsiTrailLong(Strategy):
    """SMA10/50 cross long with RSI filter and staged trail stop.

    FMZ index 3559 (Trend-Tracking-Strategy-Based-on-Moving-Average.md). Long on
    ``crossover(SMA10,SMA50)`` with ``RSI>30`` and MA20/MA50 vs MA100 filter;
    exit on 5% stop before 20% body-high profit arm, MA death cross under MA20,
    or ratcheting body-high trail after profit arm. Pine limit entry at
    ``(open+close)/2`` approximated with same-bar market. Source ``period: 1d``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    source pre-profit stop and trail remain the loss exits and are armed only once an
    entry is submitted. After a restart the stop reference is rebuilt from the actual
    average fill (``avg_px_open``); a position without a strategy record or an unexpected
    short is closed. Any exit cancels orders and latches reduce-only closes until flat
    with nothing pending.
    """

    def __init__(self, config: Sma1050RsiTrailLongConfig) -> None:
        super().__init__(config)
        # 阈值沿用 Pine 的百分制；直接构造配置时同样拒绝越界及非有限值。
        if not 0.0 < config.rsi_min <= 100.0:
            raise ValueError("rsi_min must be in (0, 100]")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.pre_profit_stop_pct <= 99.99:
            raise ValueError("pre_profit_stop_pct must be between 0.1 and 99.99")
        if not 0.01 <= config.trail_loss_pct <= 99.99:
            raise ValueError("trail_loss_pct must be between 0.01 and 99.99")
        if not 0.1 <= config.profit_arm_pct <= 10000.0:
            raise ValueError("profit_arm_pct must be between 0.1 and 10000")
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._pending_ref: float | None = None
        self._ma10 = SimpleMovingAverage(int(config.fast_length))
        self._ma20 = SimpleMovingAverage(int(config.mid_length))
        self._ma50 = SimpleMovingAverage(int(config.slow_length))
        self._ma100 = SimpleMovingAverage(int(config.filter_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._entry_price = 0.0
        self._profit_armed = False
        self._trail_stop_price = 0.0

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

    def _signals(self, bar: Bar) -> dict[str, bool]:
        long_sig, exit_sig = self._advance(bar, trade=True)
        self._pending_ref = None
        if long_sig and self._rsi.initialized:
            # Pine limit entry at (open + close) / 2 approximated with a same-bar market order.
            self._pending_ref = (bar.close.as_double() + bar.open.as_double()) / 2.0
        else:
            long_sig = False
        return {"long": long_sig, "short": False, "exit_long": exit_sig, "exit_short": False}

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Source pre-profit stop / trail; the reference is rebuilt from the fill on restart."""
        if not is_long:
            # Long-only strategy: an unexpected short is closed, never held.
            return True
        if self._entry_price <= 0.0:
            fill = self._avg_open()
            if fill is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                return True
            self._entry_price = fill
            self._profit_armed = False
            self._trail_stop_price = 0.0
        close = bar.close.as_double()
        body_hi = max(close, bar.open.as_double())
        if body_hi >= self._entry_price * (1.0 + float(self.config.profit_arm_pct) / 100.0):
            self._profit_armed = True
        if self._profit_armed:
            stop_value = body_hi * (1.0 - float(self.config.trail_loss_pct) / 100.0)
            self._trail_stop_price = max(stop_value, self._trail_stop_price)
        return self._should_exit(bar, body_hi=body_hi, close=close, low=bar.low.as_double())

    def _avg_open(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _should_exit(self, bar: Bar, *, body_hi: float, close: float, low: float) -> bool:
        if self._entry_price <= 0:
            return False
        pre_stop = self._entry_price * (1.0 - float(self.config.pre_profit_stop_pct) / 100.0)
        if not self._profit_armed and close < pre_stop:
            return True
        if self._profit_armed and self._trail_stop_price > 0 and close <= self._trail_stop_price:
            return True
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ma10.update_raw(close)
        self._ma20.update_raw(close)
        self._ma50.update_raw(close)
        self._ma100.update_raw(close)
        self._rsi.update_raw(close)

        long_sig = exit_sig = False
        if (
            trade
            and self._ma10.initialized
            and self._ma20.initialized
            and self._ma50.initialized
            and self._ma100.initialized
            and self._rsi.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast = float(self._ma10.value)
            slow = float(self._ma50.value)
            ma20 = float(self._ma20.value)
            ma100 = float(self._ma100.value)
            # 将百分制阈值缩回原生量纲，避免 0.55×100 的误差让等值信号误通过。
            rsi_val = float(self._rsi.value)
            if (
                prev_fast <= prev_slow
                and fast > slow
                and rsi_val > float(self.config.rsi_min) / 100.0
                and (ma20 >= ma100 or slow >= ma100)
            ):
                long_sig = True
            if prev_fast >= prev_slow and fast < slow and close < ma20:
                exit_sig = True

        if self._ma10.initialized and self._ma50.initialized:
            self._prev_fast = float(self._ma10.value)
            self._prev_slow = float(self._ma50.value)
        return long_sig, exit_sig

    def _clear_trade_state(self) -> None:
        self._entry_price = 0.0
        self._profit_armed = False
        self._trail_stop_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_trade_state()
        if self._deferred_entry is None:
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
        self._entry_price = self._pending_ref if self._pending_ref is not None else price
        self._profit_armed = False
        self._trail_stop_price = 0.0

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
        self._ma10.reset()
        self._ma20.reset()
        self._ma50.reset()
        self._ma100.reset()
        self._rsi.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
        self._pending_ref = None
