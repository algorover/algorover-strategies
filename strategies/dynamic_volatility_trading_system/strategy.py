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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Ema:
    """Incremental EMA with an explicit Pine-compatible warm-up gate."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._alpha = 2.0 / (length + 1.0)
        self._count = 0
        self.value: float | None = None
        self.initialized = False

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        self._count += 1
        self.initialized = self._count >= self._length
        return self.value


class _WilderAtr:
    """Wilder ATR matching the smoothing used by Pine ``ta.atr``."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._previous_close: float | None = None
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) < self._length:
                return None
            self.value = sum(self._seed) / self._length
            return self.value
        self.value = (
            (self._length - 1) * self.value + true_range
        ) / self._length
        return self.value


class _WilderRsi:
    """Wilder RSI matching the gain and loss smoothing in Pine ``ta.rsi``."""

    def __init__(self, length: int) -> None:
        self._length = length
        self._previous_close: float | None = None
        self._count = 0
        self._average_gain = 0.0
        self._average_loss = 0.0
        self.value = 50.0
        self.initialized = False

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._length:
            self._average_gain += gain
            self._average_loss += loss
            if self._count == self._length:
                self._average_gain /= self._length
                self._average_loss /= self._length
                self.initialized = True
                self._set_value()
            return
        self._average_gain = (
            (self._length - 1) * self._average_gain + gain
        ) / self._length
        self._average_loss = (
            (self._length - 1) * self._average_loss + loss
        ) / self._length
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._average_loss == 0.0:
            self.value = 100.0
        elif self._average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = self._average_gain / self._average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)


class _Macd:
    """EMA MACD which reports crossovers only after all legs are warm."""

    def __init__(self, fast: int, slow: int, signal: int) -> None:
        self._fast = _Ema(fast)
        self._slow = _Ema(slow)
        self._signal = _Ema(signal)
        self.macd = 0.0
        self.signal = 0.0
        self.previous_macd: float | None = None
        self.previous_signal: float | None = None
        self.initialized = False

    def update(self, close: float) -> None:
        fast_value = self._fast.update(close)
        slow_value = self._slow.update(close)
        if not (self._fast.initialized and self._slow.initialized):
            return
        self.previous_macd = self.macd if self._signal.value is not None else None
        self.previous_signal = self.signal if self._signal.value is not None else None
        self.macd = fast_value - slow_value
        self.signal = self._signal.update(self.macd)
        self.initialized = self._signal.initialized

    def crossed_above(self) -> bool:
        return bool(
            self.initialized
            and self.previous_macd is not None
            and self.previous_signal is not None
            and self.previous_macd <= self.previous_signal
            and self.macd > self.signal
        )

    def crossed_below(self) -> bool:
        return bool(
            self.initialized
            and self.previous_macd is not None
            and self.previous_signal is not None
            and self.previous_macd >= self.previous_signal
            and self.macd < self.signal
        )


class _CustomSupertrend:
    """Stateful translation of the custom FMZ Supertrend function."""

    def __init__(self, atr_length: int, factor: float) -> None:
        self._atr = _WilderAtr(atr_length)
        self._factor = factor
        self._previous_close: float | None = None
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        atr = self._atr.update(high, low, close)
        previous_close = self._previous_close
        self._previous_close = close
        if atr is None:
            return None
        midpoint = (high + low) / 2.0
        upper = midpoint - self._factor * atr
        lower = midpoint + self._factor * atr
        if self.value is None or previous_close is None:
            self.value = midpoint
        elif previous_close > self.value:
            self.value = max(upper, self.value)
        else:
            self.value = min(lower, self.value)
        return self.value


def _entry_signals(
    *,
    close: float,
    ema: float,
    macd_crossed_above: bool,
    macd_crossed_below: bool,
    supertrend: float,
    rsi: float,
    rsi_overbought: float,
    rsi_oversold: float,
) -> tuple[bool, bool]:
    """Return ``(long_signal, short_signal)`` for one completed signal bar."""

    long_signal = (
        close > ema
        and macd_crossed_above
        and close > supertrend
        and rsi < rsi_overbought
    )
    short_signal = (
        close < ema
        and macd_crossed_below
        and close <= supertrend
        and rsi > rsi_oversold
    )
    return long_signal, short_signal


STRATEGY_SLUG = "dynamic-volatility-trading-system"


class DynamicVolatilityTradingSystemConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    atr_length: PositiveInt = 14
    atr_take_profit_multiplier: PositiveFloat = 3.0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    supertrend_atr_length: PositiveInt = 10
    supertrend_factor: PositiveFloat = 3.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    trailing_stop_atr_multiplier: PositiveFloat = 2.0
    extreme_move_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.10
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class DynamicVolatilityTradingSystem(Strategy):
    """Fixed-timeframe EMA, MACD, RSI and custom Supertrend futures strategy.

    FMZ 484918 evaluates all signals on completed 15-minute bars. It enters on
    confirmed MACD crosses, reverses an opposite position, sets an entry-time
    ATR take-profit and trailing distance, and exits positions facing an extreme
    close-to-close move.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot
    (current equity, gross position, reserved opening orders). A reversal closes
    the opposite position reduce-only first and opens only in
    ``on_position_closed`` once flat with no working orders. Any risk exit (ATR
    take-profit, ATR trailing stop, extreme move, or an open position with no
    known exit state) cancels open orders and latches reduce-only closes until the
    strategy is actually flat with nothing pending; no entry runs on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open
    reversal and exit latch.
    """

    def __init__(self, config: DynamicVolatilityTradingSystemConfig) -> None:
        super().__init__(config)
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        if config.rsi_oversold >= config.rsi_overbought:
            raise ValueError("rsi_oversold must be less than rsi_overbought")
        if config.rsi_overbought >= 100.0:
            raise ValueError("rsi_overbought must be less than 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.trailing_stop_atr_multiplier < 0.1:
            raise ValueError("trailing_stop_atr_multiplier must be at least 0.1")
        if config.extreme_move_pct < 0.1:
            raise ValueError("extreme_move_pct must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _Ema(int(config.ema_length))
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._supertrend = _CustomSupertrend(
            int(config.supertrend_atr_length),
            float(config.supertrend_factor),
        )
        self._previous_close: float | None = None
        self._latest_move_pct: float | None = None
        self._take_profit: float | None = None
        self._trailing_distance: float | None = None
        self._trailing_extreme: float | None = None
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        signals = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short

        exit_hit = in_position and (
            self._trailing_distance is None
            or self._position_exit_required(
                is_long=is_long,
                high=high,
                low=low,
                close=close,
            )
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        side: OrderSide | None = None
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_exit_state()
        pending = self._deferred_entry
        if pending is None:
            return
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        side, price = pending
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
        self._clear_exit_state()
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._latest_move_pct = None
        if self._previous_close is not None and self._previous_close > 0.0:
            self._latest_move_pct = (
                (close - self._previous_close) / self._previous_close * 100.0
            )
        self._previous_close = close
        ema = self._ema.update(close)
        self._macd.update(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        supertrend = self._supertrend.update(high, low, close)
        if not (
            self._ema.initialized
            and self._macd.initialized
            and self._rsi.initialized
            and self._atr.value is not None
            and supertrend is not None
        ):
            return None
        return _entry_signals(
            close=close,
            ema=ema,
            macd_crossed_above=self._macd.crossed_above(),
            macd_crossed_below=self._macd.crossed_below(),
            supertrend=supertrend,
            rsi=self._rsi.value,
            rsi_overbought=float(self.config.rsi_overbought),
            rsi_oversold=float(self.config.rsi_oversold),
        )

    def _position_exit_required(
        self,
        *,
        is_long: bool,
        high: float,
        low: float,
        close: float,
    ) -> bool:
        extreme_exit = False
        if self._latest_move_pct is not None:
            threshold = float(self.config.extreme_move_pct)
            extreme_exit = (is_long and self._latest_move_pct < -threshold) or (
                not is_long and self._latest_move_pct > threshold
            )
        if extreme_exit:
            return True
        if self._take_profit is None or self._trailing_distance is None:
            return False
        if self._trailing_extreme is None:
            self._trailing_extreme = close
        if is_long:
            trailing_stop = self._trailing_extreme - self._trailing_distance
            should_exit = high >= self._take_profit or low <= trailing_stop
            self._trailing_extreme = max(self._trailing_extreme, high)
            return should_exit
        trailing_stop = self._trailing_extreme + self._trailing_distance
        should_exit = low <= self._take_profit or high >= trailing_stop
        self._trailing_extreme = min(self._trailing_extreme, low)
        return should_exit

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        atr = self._atr.value
        if quantity is None or atr is None:
            return
        take_profit_distance = float(self.config.atr_take_profit_multiplier) * atr
        self._take_profit = (
            price + take_profit_distance if side == OrderSide.BUY else price - take_profit_distance
        )
        self._trailing_distance = (
            float(self.config.trailing_stop_atr_multiplier) * atr
        )
        self._trailing_extreme = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float):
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

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _clear_exit_state(self) -> None:
        self._take_profit = None
        self._trailing_distance = None
        self._trailing_extreme = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._latest_move_pct = None
        self._clear_exit_state()
        self._exit_pending = False
        self._deferred_entry = None
