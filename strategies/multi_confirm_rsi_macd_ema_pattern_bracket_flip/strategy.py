from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "multi-confirm-rsi-macd-ema-pattern-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class MultiConfirmRsiMacdEmaPatternBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    rsi_buy_max: PositiveFloat = 70.0
    rsi_sell_min: PositiveFloat = 30.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    avg_body_length: PositiveInt = 5
    engulfing_body_mult: PositiveFloat = 1.5
    pin_shadow_ratio: PositiveFloat = 2.5
    atr_length: PositiveInt = 14
    atr_mult: PositiveFloat = 1.5
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MultiConfirmRsiMacdEmaPatternBracketFlip(Strategy):
    """EMA trend, engulfing/pin patterns, RSI and MACD with ATR brackets.

    FMZ index 4315 (Multi-Confirmation-Dynamic-TP-SL-Trading-Strategy-RSI-and-MACD-Combined-with-EMA-Trend-and-Candlestick-Pattern-Recognition.md).
    Long when price above EMA50 with bullish engulfing or pin bar, RSI below 70 and
    MACD above signal; short mirrored below EMA. Symmetric ATR×1.5 take-profit and
    stop from entry close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders. The ATR bracket (the source loss
    exit) is armed when the entry is submitted; a bracket hit, or a position with no
    armed bracket or no strategy position record (e.g. after a restart), cancels open
    orders and closes reduce-only, latched until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    unarmed-position protection and exit latch.
    """

    def __init__(self, config: MultiConfirmRsiMacdEmaPatternBracketFlipConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._body_sizes: deque[float] = deque(maxlen=int(config.avg_body_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._exit_hit(high, low, is_long=is_long)

        signals = self._advance(bar, trade=True)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        if signals is None or self._has_pending():
            return
        buy_sig, sell_sig = signals
        if buy_sig and not is_long:
            side = OrderSide.BUY
        elif sell_sig and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._strategy_position() is None or self._stop_price <= 0.0:
            # No strategy record or no armed bracket (e.g. restart): exit rather than hold.
            return True
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _set_brackets(self, close: float, *, is_long: bool) -> None:
        atr = self._atr.value
        if atr is None:
            self._stop_price = 0.0
            self._take_profit_price = 0.0
            return
        offset = float(atr) * float(self.config.atr_mult)
        if is_long:
            self._take_profit_price = close + offset
            self._stop_price = close - offset
        else:
            self._take_profit_price = close - offset
            self._stop_price = close + offset

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _clear_exit_state(self) -> None:
        self._clear_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close

        self._ema.update_raw(close)
        self._rsi.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._atr.update(high, low, close)
        body = abs(close - open_)
        self._body_sizes.append(body)

        macd_line = signal_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
            if self._macd_signal.initialized:
                signal_line = float(self._macd_signal.value)

        if not (
            self._ema.initialized
            and self._rsi.initialized
            and self._macd_signal.initialized
            and prev_open is not None
            and prev_close is not None
            and len(self._body_sizes) >= int(self.config.avg_body_length)
        ):
            self._prev_open = open_
            self._prev_close = close
            return None

        ema_val = float(self._ema.value)
        rsi_val = float(self._rsi.value) * 100.0
        prev_body = abs(prev_close - prev_open)
        avg_body = sum(self._body_sizes) / len(self._body_sizes)
        engulf_mult = float(self.config.engulfing_body_mult)

        bullish_engulfing = (
            prev_close < prev_open
            and close > open_
            and close > prev_open
            and open_ < prev_close
            and body > prev_body * engulf_mult
            and body > avg_body
            and close > ema_val
        )
        bearish_engulfing = (
            prev_close > prev_open
            and close < open_
            and close < prev_open
            and open_ > prev_close
            and body > prev_body * engulf_mult
            and body > avg_body
            and close < ema_val
        )

        candle_size = high - low
        upper_shadow = high - max(open_, close)
        lower_shadow = min(open_, close) - low
        pin_mult = float(self.config.pin_shadow_ratio)
        bullish_pin = (
            candle_size > 0.0
            and lower_shadow > candle_size * 0.66
            and upper_shadow < candle_size * 0.33
            and lower_shadow > body * pin_mult
            and close > ema_val
        )
        bearish_pin = (
            candle_size > 0.0
            and upper_shadow > candle_size * 0.66
            and lower_shadow < candle_size * 0.33
            and upper_shadow > body * pin_mult
            and close < ema_val
        )

        buy_sig = (
            trade
            and (bullish_engulfing or bullish_pin)
            and rsi_val < float(self.config.rsi_buy_max)
            and macd_line > signal_line
        )
        sell_sig = (
            trade
            and (bearish_engulfing or bearish_pin)
            and rsi_val > float(self.config.rsi_sell_min)
            and macd_line < signal_line
        )
        self._prev_open = open_
        self._prev_close = close
        if not trade:
            return False, False
        return buy_sig, sell_sig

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
        self._clear_exit_state()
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _strategy_position(self):
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return positions[0] if positions else None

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
        self._set_brackets(price, is_long=side == OrderSide.BUY)

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._rsi.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._body_sizes.clear()
        self._prev_open = None
        self._prev_close = None
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_brackets()
