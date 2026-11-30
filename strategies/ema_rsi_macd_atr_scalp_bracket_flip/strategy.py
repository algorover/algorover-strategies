from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-rsi-macd-atr-scalp-bracket-flip"


class EmaRsiMacdAtrScalpBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ema_length: PositiveInt = 5
    long_ema_length: PositiveInt = 15
    rsi_length: PositiveInt = 7
    rsi_overbought: PositiveFloat = 80.0
    rsi_oversold: PositiveFloat = 20.0
    macd_fast: PositiveInt = 6
    macd_slow: PositiveInt = 13
    macd_signal: PositiveInt = 5
    atr_length: PositiveInt = 5
    atr_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiMacdAtrScalpBracketFlip(Strategy):
    """EMA cross with RSI and MACD filters; symmetric ATR brackets at entry.

    FMZ index 4012 (Multi-Indicator-High-Leverage-Short-Term-Trading-Strategy.md).
    Long on short EMA crossing above long EMA with RSI below overbought and MACD above
    signal; short mirrored with RSI above oversold and MACD below signal. Brackets at
    signal close ± ATR×1.5. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The ATR stop fixed at the signal close is the loss exit; a bracket
    breach, or a position without known brackets (restart/external), closes reduce-only and
    latches (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit latch.
    """

    def __init__(self, config: EmaRsiMacdAtrScalpBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ema = ExponentialMovingAverage(int(config.short_ema_length))
        self._long_ema = ExponentialMovingAverage(int(config.long_ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float, float] | None = None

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            self._clear_brackets()
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        atr = float(self._atr.value)
        mult = float(self.config.atr_multiplier)
        if long_sig and not is_long:
            side, stop, take = OrderSide.BUY, close - mult * atr, close + mult * atr
        elif short_sig and not is_short:
            side, stop, take = OrderSide.SELL, close + mult * atr, close - mult * atr
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close, stop, take)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, stop, take)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, stop, take = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, stop, take)

    def _open(self, side: OrderSide, price: float, stop: float, take: float) -> None:
        self._stop_price = stop
        self._take_profit_price = take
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._short_ema.update_raw(close)
        self._long_ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        if not all(
            x.initialized
            for x in (
                self._short_ema,
                self._long_ema,
                self._rsi,
                self._macd_fast,
                self._macd_slow,
                self._atr,
            )
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        short_val = float(self._short_ema.value)
        long_val = float(self._long_ema.value)
        signal_line = float(self._macd_signal.value)
        rsi_val = float(self._rsi.value) * 100.0
        long_sig = short_sig = False
        if trade and prev_short is not None and prev_long is not None:
            long_sig = (
                _crossed_over(prev_short, prev_long, short_val, long_val)
                and rsi_val < float(self.config.rsi_overbought)
                and macd_line > signal_line
            )
            short_sig = (
                _crossed_under(prev_short, prev_long, short_val, long_val)
                and rsi_val > float(self.config.rsi_oversold)
                and macd_line < signal_line
            )
        self._prev_short = short_val
        self._prev_long = long_val
        if not trade:
            return False, False
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold.
            return True
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._prev_short = self._prev_long = None
        self._clear_brackets()
        self._exit_pending = False
        self._deferred_entry = None
