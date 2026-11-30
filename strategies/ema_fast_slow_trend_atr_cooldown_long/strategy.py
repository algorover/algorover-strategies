from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-fast-slow-trend-atr-cooldown-long"

def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class EmaFastSlowTrendAtrCooldownLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 3
    slow_ema_length: PositiveInt = 8
    trend_ema_length: PositiveInt = 55
    atr_length: PositiveInt = 14
    trade_interval_bars: PositiveInt = 72
    stop_loss_atr_mult: PositiveFloat = 1.2
    take_profit_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaFastSlowTrendAtrCooldownLong(Strategy):
    """Fast/slow EMA cross long with trend EMA, ATR brackets and bar cooldown.

    FMZ index 3799 (Multi-Timeframe-Volatility-Tracking-Quantitative-Strategy.md). Article
    describes monthly/weekly volatility zones but executable Pine is EMA(3/8/55) crossover
    long-only with ``close > trendEMA``, ``tradeInterval`` bar cooldown and ATR bracket exits.
    Chart TF: source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``. Plot-only cross markers omitted.
    Pine fixed contract sizing replaced with managed capital-fraction sizing.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ATR stop/target is armed at the signal close and then
    re-anchored every bar to the actual average entry price (``avg_px_open``) with the
    current ATR. After a restart without recorded brackets the levels are rebuilt from
    ``avg_px_open``; when that is impossible (no strategy position record or ATR not warm)
    the position is closed. A bracket hit cancels open orders and latches reduce-only
    closing until flat with nothing pending; no entry happens on that path.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, restart bracket rebuild
    and exit latch.
    """

    def __init__(self, config: EmaFastSlowTrendAtrCooldownLongConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._trend = ExponentialMovingAverage(int(config.trend_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._bars_since_trade = 10**9
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        exit_now = self._exit_pending or (is_long and self._bracket_hit(high=high, low=low))

        long_sig = self._advance(bar, trade=True)
        if exit_now:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            self._refresh_brackets()
            return
        if self._has_pending() or not long_sig:
            return
        close = bar.close.as_double()
        if not self._enter(close):
            return
        self._arm_brackets(close)
        self._bars_since_trade = 0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._clear_brackets()
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._trend.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = False
        if (
            trade
            and self._prev_fast is not None
            and self._prev_slow is not None
            and self._fast.initialized
            and self._slow.initialized
            and self._trend.initialized
            and self._atr.initialized
        ):
            fast = float(self._fast.value)
            slow = float(self._slow.value)
            trend = float(self._trend.value)
            ema_cross = crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            cooldown_ok = self._bars_since_trade >= int(self.config.trade_interval_bars)
            flat = not self.portfolio.is_net_long(self.config.instrument_id)
            long_sig = ema_cross and close > trend and cooldown_ok and flat

        if self._fast.initialized:
            self._prev_fast = float(self._fast.value)
        if self._slow.initialized:
            self._prev_slow = float(self._slow.value)
        self._bars_since_trade += 1
        return long_sig

    def _arm_brackets(self, close: float) -> None:
        atr = float(self._atr.value)
        self._stop_price = close - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr

    def _refresh_brackets(self) -> None:
        if not self._atr.initialized:
            return
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        atr = float(self._atr.value)
        self._stop_price = entry - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = entry + float(self.config.take_profit_atr_mult) * atr

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Restart or lost state: rebuild from the actual average entry price.
            self._refresh_brackets()
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # No strategy position record or ATR not warm: exit rather than hold unprotected.
            return True
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._trend.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._bars_since_trade = 10**9
        self._clear_brackets()
        self._exit_pending = False
