from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-engulf-rsi-atr-bracket-long"


@dataclass(frozen=True)
class PriorBar:
    open: float
    high: float
    low: float
    close: float


class EmaEngulfRsiAtrBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 300
    long_ema_length: PositiveInt = 600
    rsi_length: PositiveInt = 42
    rsi_threshold: float = 50.0
    atr_length: PositiveInt = 42
    stop_loss_atr_mult: PositiveFloat = 1.1
    take_profit_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaEngulfRsiAtrBracketLong(Strategy):
    """Bullish engulfing with EMA trend, RSI filter and ATR brackets.

    FMZ index 3775 (Multi-Period-EMA-Crossover-with-RSI-Momentum-and-ATR-Volatility-Based-
    Trend-Following-Strategy.md). Long on bullish engulfing when ``ema_short > ema_long`` and
    ``rsi > 50``; ``strategy.exit`` at entry avg ± ATR multiples refreshed each bar. Source
    ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 3h); EMA/RSI/ATR lengths scaled
    ×3 to preserve lookback window.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The ATR stop is anchored on the actual average fill price.
    A bracket hit cancels open orders and latches reduce-only closing until actually flat
    with nothing pending. A long without recorded brackets (restart) gets them rebuilt from
    ``avg_px_open`` and the current ATR before the check; if they cannot be rebuilt, or the
    net position has no strategy position record, it is closed through the latch.

    Changelog 2026-08-17: seed brackets from signal close when fill is not yet visible.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch, restart rebuild.
    """

    def __init__(self, config: EmaEngulfRsiAtrBracketLongConfig) -> None:
        super().__init__(config)
        if config.short_ema_length >= config.long_ema_length:
            raise ValueError("short_ema_length must be less than long_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_atr_mult <= 20.0:
            raise ValueError("stop_loss_atr_mult must be between 0.1 and 20")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short = ExponentialMovingAverage(int(config.short_ema_length))
        self._long = ExponentialMovingAverage(int(config.long_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_bar: PriorBar | None = None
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

        exiting = False
        if self._exit_pending:
            exiting = self._latch_exit(is_long)
        elif is_long:
            if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
                # Restart without recorded brackets: rebuild from the actual fill.
                self._refresh_brackets()
            if not self._has_position_record() or self._stop_price <= 0.0:
                exiting = self._latch_exit(True)
            elif self._bracket_hit(high=high, low=low):
                exiting = self._latch_exit(True)

        long_sig = self._advance(bar, trade=True)
        if exiting:
            return
        if self.portfolio.is_net_long(self.config.instrument_id):
            self._refresh_brackets()
            return
        if self._has_pending() or not long_sig:
            return
        close = bar.close.as_double()
        if self._enter(close):
            self._refresh_brackets(fallback_entry=close)

    def _has_position_record(self) -> bool:
        return bool(
            self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
        )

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
        open_ = bar.open.as_double()
        low = bar.low.as_double()
        self._short.update_raw(close)
        self._long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.handle_bar(bar)

        long_sig = False
        prev = self._prev_bar
        if (
            trade
            and prev is not None
            and self._short.initialized
            and self._long.initialized
            and self._rsi.initialized
            and self._atr.initialized
        ):
            engulfing = (
                close > prev.open
                and open_ < prev.close
                and close > open_
            )
            rsi = float(self._rsi.value) * 100.0
            long_sig = (
                engulfing
                and float(self._short.value) > float(self._long.value)
                and rsi > float(self.config.rsi_threshold)
            )

        self._prev_bar = PriorBar(open=open_, high=bar.high.as_double(), low=low, close=close)
        return long_sig

    def _refresh_brackets(self, *, fallback_entry: float | None = None) -> None:
        if not self._atr.initialized:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            entry = float(positions[0].avg_px_open)
        elif fallback_entry is not None:
            entry = fallback_entry
        else:
            return
        atr = float(self._atr.value)
        self._stop_price = entry - float(self.config.stop_loss_atr_mult) * atr
        self._take_profit_price = entry + float(self.config.take_profit_atr_mult) * atr

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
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
        self._short.reset()
        self._long.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_bar = None
        self._clear_brackets()
        self._exit_pending = False
