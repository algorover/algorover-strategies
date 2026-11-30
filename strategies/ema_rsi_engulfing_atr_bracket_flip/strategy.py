from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


@dataclass(frozen=True)
class _PriorBar:
    open: float
    close: float


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


STRATEGY_SLUG = "ema-rsi-engulfing-atr-bracket-flip"


class EmaRsiEngulfingAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_length: PositiveInt = 50
    slow_ema_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_low: float = 45.0
    rsi_high: float = 55.0
    atr_length: PositiveInt = 14
    take_profit_pct: PositiveFloat = 0.001
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaRsiEngulfingAtrBracketFlip(Strategy):
    """EMA trend, neutral RSI, engulfing entry with ATR stop and fixed TP bracket.

    FMZ index 5804 (黄金趋势通道反转突破动量策略-Gold-Trend-Channel-Reversal-Momentum-Strategy.md).
    Long when EMA50>EMA200, RSI in 45-55, bullish engulfing, close>EMA50; short mirrored.
    Bracket: stop at signal close±ATR(14); take profit at ``take_profit_pct`` (Pine gold
    ``20*0.10`` pip target ≈0.1% of price). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The ATR stop fixed at the signal close is the loss exit; a bracket
    breach, or a position without known brackets (restart/external), closes reduce-only and
    latches (cancel open orders, keep closing) until actually flat with nothing pending.

    Changelog 2026-08-21: check bracket on entry bar after ``strategy.exit`` levels are set.
    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip, exit
    latch; brackets are checked from the bar after the entry fill.
    """

    def __init__(self, config: EmaRsiEngulfingAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_length >= config.slow_ema_length:
            raise ValueError("fast_ema_length must be less than slow_ema_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be a fraction between 0 and 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_bar: _PriorBar | None = None
        self._vol_stop_price = 0.0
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            is_long, bar.high.as_double(), bar.low.as_double(),
        )
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            self._clear_bracket()
            is_long = is_short = in_position = False
        if self._has_pending() or (not long_sig and not short_sig):
            return

        close = bar.close.as_double()
        atr_val = float(self._atr.value) if self._atr.initialized else 0.0
        tp_pct = float(self.config.take_profit_pct)

        if long_sig and not is_long:
            side, stop, take = OrderSide.BUY, close - atr_val, close * (1.0 + tp_pct)
        elif short_sig and not is_short:
            side, stop, take = OrderSide.SELL, close + atr_val, close * (1.0 - tp_pct)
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
        self._vol_stop_price = stop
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update(close)
        self._atr.update_raw(high, low, close)

        long_sig = short_sig = False
        prev = self._prev_bar
        if (
            trade
            and prev is not None
            and self._fast.initialized
            and self._slow.initialized
            and self._rsi.initialized
            and self._atr.initialized
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            rsi_val = float(self._rsi.value)
            rsi_ok = float(self.config.rsi_low) <= rsi_val <= float(self.config.rsi_high)
            bull_engulf = (
                close > open_
                and prev.close < prev.open
                and close > prev.close
                and open_ < prev.close
            )
            bear_engulf = (
                close < open_
                and prev.close > prev.open
                and close < prev.close
                and open_ > prev.close
            )
            long_sig = fast_val > slow_val and rsi_ok and bull_engulf and close > fast_val
            short_sig = fast_val < slow_val and rsi_ok and bear_engulf and close < fast_val

        self._prev_bar = _PriorBar(open_, close)
        return long_sig, short_sig

    def _bracket_hit(self, is_long: bool, high: float, low: float) -> bool:
        if self._vol_stop_price <= 0.0 or self._take_profit_price <= 0.0:
            # Position without known brackets (restart/external): exit rather than hold.
            return True
        if is_long:
            return low <= self._vol_stop_price or high >= self._take_profit_price
        return high >= self._vol_stop_price or low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._vol_stop_price = 0.0
        self._take_profit_price = 0.0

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
        self._fast.reset()
        self._slow.reset()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._atr.reset()
        self._prev_bar = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
