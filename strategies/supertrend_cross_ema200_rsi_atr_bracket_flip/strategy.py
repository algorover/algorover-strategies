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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "supertrend-cross-ema200-rsi-atr-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)``."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend


class SupertrendCrossEma200RsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length: PositiveInt = 30
    supertrend_multiplier: PositiveFloat = 3.0
    ema_length: PositiveInt = 600
    rsi_length: PositiveInt = 42
    use_rsi_filter: bool = True
    rsi_threshold: PositiveFloat = 50.0
    stop_loss_atr_mult: PositiveFloat = 1.5
    take_profit_risk_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SupertrendCrossEma200RsiAtrBracketFlip(Strategy):
    """SuperTrend close cross with EMA200 and RSI filter plus ATR brackets.

    FMZ index 4286 (Multi-Indicator-Trend-Confirmation-Dynamic-Risk-Management-Trading-Strategy.md).
    Long on close crossing above SuperTrend with price above EMA and RSI above 50; short on
    crossunder below EMA with RSI below 50. ATR stop and 2R take-profit at entry. Source
    ``period: 3h`` unsupported on Binance → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths
    scaled ×3 (3h/1h).

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the account-balance ``notional_fraction``). A
    signal against an open position closes it reduce-only first and defers the new entry
    (and its brackets) until ``on_position_closed`` proves the account flat with no pending
    orders. A bracket hit, or an open position without bracket state after a restart,
    cancels orders and latches reduce-only closes until flat with nothing pending.
    ``on_stop`` cancels orders and closes reduce-only.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    bracket exit latch, restart protection and shutdown close.
    """

    def __init__(self, config: SupertrendCrossEma200RsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_atr_mult < 0.1:
            raise ValueError("stop_loss_atr_mult must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = _PineSupertrend(int(config.atr_length), float(config.supertrend_multiplier))
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_line: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_exit(long=is_long, high=high, low=low)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
            self._clear_brackets()
        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig, atr_val = signals
        if buy_sig and not is_long and atr_val is not None:
            side, opposite = OrderSide.BUY, is_short
        elif sell_sig and not is_short and atr_val is not None:
            side, opposite = OrderSide.SELL, is_long
        else:
            return
        if opposite:
            # Close the opposite position first; open only once actually flat.
            self._clear_brackets()
            self._deferred_entry = (side, close, atr_val)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close, atr_val)

    def _open(self, side: OrderSide, close: float, atr_val: float) -> None:
        self._set_brackets(close, atr_val, long=side == OrderSide.BUY)
        self._enter(side, close)

    def _bracket_exit(self, *, long: bool, high: float, low: float) -> bool:
        """Bracket stop/target from entry; a position without bracket state (restart) exits."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        return self._bracket_hit(long=long, high=high, low=low)

    def _set_brackets(self, entry: float, atr_val: float, *, long: bool) -> None:
        sl_dist = float(self.config.stop_loss_atr_mult) * atr_val
        if long:
            self._stop_price = entry - sl_dist
            self._take_profit_price = entry + float(self.config.take_profit_risk_mult) * sl_dist
        else:
            self._stop_price = entry + sl_dist
            self._take_profit_price = entry - float(self.config.take_profit_risk_mult) * sl_dist

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_line = self._prev_line
        line = self._supertrend.update(high, low, close)
        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        if line is None or not (self._ema.initialized and self._rsi.initialized):
            self._prev_close = close
            self._prev_line = line
            return None
        ema_val = float(self._ema.value)
        rsi_val = float(self._rsi.value)
        rsi_ok_long = not self.config.use_rsi_filter or rsi_val > float(self.config.rsi_threshold)
        rsi_ok_short = not self.config.use_rsi_filter or rsi_val < float(self.config.rsi_threshold)
        buy_sig = False
        sell_sig = False
        if prev_close is not None and prev_line is not None:
            buy_sig = _crossed_over(prev_close, prev_line, close, line) and close > ema_val and rsi_ok_long
            sell_sig = _crossed_under(prev_close, prev_line, close, line) and close < ema_val and rsi_ok_short
        self._prev_close = close
        self._prev_line = line
        atr_val = self._supertrend.atr
        if not trade:
            return buy_sig, sell_sig, atr_val
        return buy_sig, sell_sig, atr_val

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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
        self._exit_pending = False
        self._deferred_entry = None
        self._supertrend = _PineSupertrend(
            int(self.config.atr_length),
            float(self.config.supertrend_multiplier),
        )
        self._ema.reset()
        self._rsi.reset()
        self._prev_close = None
        self._prev_line = None
        self._clear_brackets()
