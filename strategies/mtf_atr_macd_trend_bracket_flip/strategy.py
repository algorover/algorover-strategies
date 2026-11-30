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


STRATEGY_SLUG = "mtf-atr-macd-trend-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class MtfAtrMacdTrendBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_bar_spec: str = "1-DAY-LAST-EXTERNAL"
    ema_short_length: PositiveInt = 9
    ema_long_length: PositiveInt = 21
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveInt = 70
    rsi_oversold: PositiveInt = 30
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.5
    atr_take_mult: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    use_htf_filter: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfAtrMacdTrendBracketFlip(Strategy):
    """EMA/MACD/RSI trend entries with daily HTF filter and ATR bracket exits.

    FMZ index 4307 (Multi-Timeframe-Trend-Following-Trading-System-with-ATR-and-MACD-Integration.md).
    Long/short on EMA cross with RSI not at extremes, MACD direction, and optional higher-TF
    EMA filter; ratcheting ATR stop and fixed ATR take-profit while in position; opposite
    signal triggers exit. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; HTF ``D`` uses
    the same daily feed. 2026-08-19: arm ATR brackets on the entry bar.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). An opposite signal closes reduce-only first
    and the reversal entry opens only in ``on_position_closed`` once flat with nothing
    pending. The ratcheting ATR stop and ATR take profit are kept; bracket exits latch
    until flat with nothing pending. A position without recorded bracket state (e.g.
    after a restart) or without a strategy position record is closed through the same
    latch because the ATR stop has no preset distance to rebuild from. The Nautilus RSI
    value is on a 0-1 scale while the thresholds are 0-100; the port keeps that
    comparison.
    """

    def __init__(self, config: MtfAtrMacdTrendBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.01:
            raise ValueError("atr_stop_mult must be at least 0.01")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = BarType.from_str(f"{config.instrument_id}-{config.htf_bar_spec}")
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._htf_ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_short: float | None = None
        self._prev_long: float | None = None
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        if self.config.use_htf_filter and self.htf_bar_type != self.signal_bar_type:
            self.request_bars(self.htf_bar_type, start=start)
            self.subscribe_bars(self.htf_bar_type)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.htf_bar_type and self.htf_bar_type != self.signal_bar_type:
            self._htf_ema_long.update_raw(data.close.as_double())
        elif data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.htf_bar_type and self.htf_bar_type != self.signal_bar_type:
            self._htf_ema_long.update_raw(bar.close.as_double())
            return
        if bar.bar_type != self.signal_bar_type:
            return

        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        state = self._advance(bar, trade=True)
        if state is None:
            if not (in_position or self._exit_pending):
                return
            # Keep protecting an open position even before signals are available.
            state = {"long": False, "short": False, "atr": 0.0}

        long_cond = state["long"]
        short_cond = state["short"]
        atr_val = state["atr"]

        exit_hit = in_position and self._bracket_hit(long=is_long, high=high, low=low)
        if exit_hit:
            self._clear_brackets()
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if (is_long and short_cond) or (is_short and long_cond):
            # Opposite signal: close reduce-only first; the reversal opens once flat.
            self._clear_brackets()
            reverse = None
            if short_cond and self.config.allow_short:
                reverse = OrderSide.SELL
            elif long_cond and self.config.allow_long:
                reverse = OrderSide.BUY
            if reverse is None or self._has_pending():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._flip(reverse, close)
            is_long = reverse == OrderSide.BUY
            is_short = not is_long
        else:
            if self._has_pending():
                return
            if long_cond and self.config.allow_long and not is_long:
                self._clear_brackets()
                self._enter(OrderSide.BUY, close)
                is_long = True
            elif short_cond and self.config.allow_short and not is_short:
                self._clear_brackets()
                self._enter(OrderSide.SELL, close)
                is_short = True

        if is_long and atr_val > 0.0:
            candidate = close - atr_val * float(self.config.atr_stop_mult)
            self._trail_stop = candidate if self._trail_stop == 0.0 else max(self._trail_stop, candidate)
            self._take_profit = close + atr_val * float(self.config.atr_take_mult)
        elif is_short and atr_val > 0.0:
            candidate = close + atr_val * float(self.config.atr_stop_mult)
            self._trail_stop = candidate if self._trail_stop == 0.0 else min(self._trail_stop, candidate)
            self._take_profit = close - atr_val * float(self.config.atr_take_mult)

    def _htf_ok(self, close: float) -> tuple[bool, bool]:
        if not self.config.use_htf_filter:
            return True, True
        if not self._htf_ema_long.initialized:
            return False, False
        htf_long = float(self._htf_ema_long.value)
        return close > htf_long, close < htf_long

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        if self.htf_bar_type == self.signal_bar_type:
            self._htf_ema_long.update_raw(close)

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)

        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._rsi.initialized
            and self._atr.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        short_val = float(self._ema_short.value)
        long_val = float(self._ema_long.value)
        rsi_val = float(self._rsi.value)
        signal_line = float(self._macd_signal.value)
        atr_val = float(self._atr.value)
        prev_short = self._prev_short
        prev_long = self._prev_long
        self._prev_short = short_val
        self._prev_long = long_val

        if not trade or prev_short is None or prev_long is None:
            return None

        htf_long_ok, htf_short_ok = self._htf_ok(close)
        long_cond = (
            _crossed_over(prev_short, prev_long, short_val, long_val)
            and rsi_val < float(self.config.rsi_overbought)
            and htf_long_ok
            and macd_line > signal_line
        )
        short_cond = (
            _crossed_under(prev_short, prev_long, short_val, long_val)
            and rsi_val > float(self.config.rsi_oversold)
            and htf_short_ok
            and macd_line < signal_line
        )
        return {"long": long_cond, "short": short_cond, "atr": atr_val}

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if not self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._trail_stop <= 0.0:
            # No recorded ATR stop (e.g. restart): close instead of holding unprotected.
            return True
        if long:
            return low <= self._trail_stop or high >= self._take_profit
        return high >= self._trail_stop or low <= self._take_profit

    def _clear_brackets(self) -> None:
        self._trail_stop = 0.0
        self._take_profit = 0.0

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        if self.config.use_htf_filter and self.htf_bar_type != self.signal_bar_type:
            self.unsubscribe_bars(self.htf_bar_type)
