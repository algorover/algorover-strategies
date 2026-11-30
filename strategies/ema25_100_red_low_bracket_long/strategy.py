from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema25-100-red-low-bracket-long"


class Ema25100RedLowBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 25
    ema_slow_length: PositiveInt = 100
    breakeven_profit_pct: PositiveFloat = 2.0
    risk_reward_multiple: PositiveFloat = 3.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema25100RedLowBracketLong(Strategy):
    """EMA25/100 bullish cross long with red-candle stop and 1:3 reward bracket.

    FMZ index 5240 (Adaptive-EMA-Dynamic-Position-Break-out-Trading-Strategy.md).
    Pine: ``crossover(emaFast, emaSlow)`` opens long; stop at the most recent red candle
    low below the slow EMA; take profit at ``close + 3 * (close - stop)``; when floating
    profit reaches 2% the stop ratchets to entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Long only.
    Changelog 2026-08-20 review: bracket exits before pending gate; breakeven ratchet each
    bar (Pine nests 2% check inside crossover block only).

    Managed runtime contract (V3): one long position; the opening is sized by the
    shared capital-fraction decision against the Runtime exposure snapshot and the
    bracket is recorded only when the order is submitted. A stop/take-profit hit, or
    a long whose bracket is unknown (e.g. after a restart), cancels orders and
    latches reduce-only closes until actually flat with no pending orders.
    """

    def __init__(self, config: Ema25100RedLowBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._last_red_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._breakeven_armed = False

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        long_sig = self._advance(bar, trade=True)

        if self._exit_pending:
            self._latch_exit()
            return
        if is_long:
            entry = self._entry_price or self._average_entry()
            if entry and entry > 0.0:
                profit_pct = (close - entry) / entry * 100.0
                if profit_pct >= float(self.config.breakeven_profit_pct):
                    self._stop_price = max(self._stop_price, entry)
                    self._breakeven_armed = True
            if (
                self._stop_price <= 0.0
                or low <= self._stop_price
                or (self._take_profit_price > 0.0 and high >= self._take_profit_price)
            ):
                self._clear_bracket()
                self._latch_exit()
            return

        if not long_sig or self._has_pending():
            return

        stop = self._last_red_low
        if stop is None or stop >= close:
            stop = low
        risk = close - stop
        if risk <= 0.0 or not self._enter(close):
            return
        self._entry_price = close
        self._stop_price = stop
        self._take_profit_price = close + float(self.config.risk_reward_multiple) * risk
        self._breakeven_armed = False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)

        if self._ema_slow.initialized and close < open_px and close < float(self._ema_slow.value):
            self._last_red_low = low

        long_sig = False
        if (
            trade
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._ema_fast.value)
            slow_val = float(self._ema_slow.value)
            if prev_fast <= prev_slow and fast_val > slow_val:
                long_sig = True

        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_slow = float(self._ema_slow.value)
        return long_sig

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_price = 0.0
        self._breakeven_armed = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_fast = None
        self._prev_slow = None
        self._last_red_low = None
        self._clear_bracket()
        self._exit_pending = False
