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
from nautilus_trader.indicators import MovingAverageType, SimpleMovingAverage, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-macd-stochastic-trend"


def _entry_signals(
    *,
    previous_k: float | None,
    current_k: float | None,
    macd: float | None,
    close: float,
    moving_average: float | None,
    lead_line_1: float | None,
    lead_line_2: float | None,
) -> tuple[bool, bool]:
    """Return the source long and short conditions for one completed bar."""
    if None in (previous_k, current_k, macd, moving_average, lead_line_1, lead_line_2):
        return False, False
    assert previous_k is not None and current_k is not None and macd is not None
    assert moving_average is not None and lead_line_1 is not None and lead_line_2 is not None
    long_signal = (
        previous_k <= 20.0
        and current_k > 20.0
        and macd > 0.0
        and close > moving_average
        and close > lead_line_1
        and close > lead_line_2
    )
    short_signal = (
        previous_k >= 80.0
        and current_k < 80.0
        and macd < 0.0
        and close < moving_average
        and close < lead_line_1
        and close < lead_line_2
    )
    return long_signal, short_signal


class _PineMovingAverage:
    """Small stateful implementation of the moving averages selected by the source."""

    def __init__(self, length: int, kind: str) -> None:
        self.length = length
        self.kind = kind.upper()
        self.values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self.values.append(value)
        if self.kind in {"SMA", "RMA", "WMA"} and len(self.values) < self.length:
            return None
        if self.kind == "SMA":
            self.value = sum(self.values) / self.length
        elif self.kind == "WMA":
            denominator = self.length * (self.length + 1) / 2
            self.value = sum((index + 1) * item for index, item in enumerate(self.values)) / denominator
        elif self.kind == "EMA":
            alpha = 2.0 / (self.length + 1.0)
            self.value = value if self.value is None else alpha * value + (1.0 - alpha) * self.value
        elif self.kind == "RMA":
            if self.value is None:
                self.value = sum(self.values) / self.length
            else:
                self.value = (self.value * (self.length - 1) + value) / self.length
        else:
            raise ValueError(f"Unsupported moving average type: {self.kind}")
        return self.value

    def reset(self) -> None:
        self.values.clear()
        self.value = None


class IchimokuCloudMacdStochasticTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_length: PositiveInt = 9
    base_length: PositiveInt = 26
    span_b_length: PositiveInt = 52
    displacement: PositiveInt = 26
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    macd_oscillator_sma: bool = False
    macd_signal_sma: bool = False
    stochastic_k_length: PositiveInt = 5
    stochastic_k_smoothing: PositiveInt = 3
    stochastic_d_smoothing: PositiveInt = 3
    atr_length: PositiveInt = 8
    stop_atr_multiple: PositiveFloat = 1.0
    take_profit_atr_multiple: PositiveFloat = 1.0
    atr_smoothing: str = "RMA"
    position_side: str = "Both"
    moving_average_length: PositiveInt = 100
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 21


class IchimokuCloudMacdStochasticTrend(Strategy):
    """Ichimoku, MACD, stochastic, and moving-average trend strategy.

    FMZ strategy 441048 evaluates every condition on completed four-hour bars.
    The Ichimoku lead lines retain the source's backward displacement lookup,
    while stop and take-profit distances freeze the ATR observed at entry.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. An ATR stop or
    take-profit hit cancels orders and latches reduce-only closes until actually
    flat. A position found without bracket state (restart) has its brackets
    rebuilt from the actual average fill and the current ATR, or is closed
    through the latch when ATR is unavailable.
    """

    def __init__(self, config: IchimokuCloudMacdStochasticTrendConfig) -> None:
        super().__init__(config)
        if config.position_side not in {"Long", "Short", "Both"}:
            raise ValueError("position_side must be Long, Short, or Both")
        if config.atr_smoothing.upper() not in {"RMA", "SMA", "EMA", "WMA"}:
            raise ValueError("atr_smoothing must be RMA, SMA, EMA, or WMA")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_multiple < 0.1:
            raise ValueError("stop_atr_multiple must be >= 0.1")
        self._pending_reversal: tuple[OrderSide, float, float] | None = None
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        cloud_history = int(config.displacement)
        self._highs: deque[float] = deque(maxlen=int(config.span_b_length))
        self._lows: deque[float] = deque(maxlen=int(config.span_b_length))
        self._lead_1_history: deque[float] = deque(maxlen=cloud_history)
        self._lead_2_history: deque[float] = deque(maxlen=cloud_history)
        self._price_average = SimpleMovingAverage(int(config.moving_average_length))
        self._stochastic = Stochastics(
            int(config.stochastic_k_length),
            int(config.stochastic_d_smoothing),
            int(config.stochastic_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        oscillator_kind = "SMA" if config.macd_oscillator_sma else "EMA"
        signal_kind = "SMA" if config.macd_signal_sma else "EMA"
        self._macd_fast = _PineMovingAverage(int(config.macd_fast_length), oscillator_kind)
        self._macd_slow = _PineMovingAverage(int(config.macd_slow_length), oscillator_kind)
        self._macd_signal = _PineMovingAverage(int(config.macd_signal_length), signal_kind)
        self._atr = _PineMovingAverage(int(config.atr_length), config.atr_smoothing)
        self._previous_close: float | None = None
        self._previous_k: float | None = None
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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if not self._exit_pending and (is_long or is_short):
            if not self._brackets_set():
                self._rebuild_brackets(is_long=is_long)
            if self._brackets_set() and self._bracket_hit(high, low, is_long=is_long):
                self._exit_pending = True

        long_signal, short_signal, atr = self._advance(bar, trade=True)
        if self._exit_pending:
            self._run_exit_latch()
            return
        if self._has_pending() or atr is None:
            return

        close = bar.close.as_double()
        allow_long = self.config.position_side in {"Long", "Both"}
        allow_short = self.config.position_side in {"Short", "Both"}
        if long_signal and allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close, atr)
            else:
                self._set_brackets(close, atr, is_long=True)
                self._enter(OrderSide.BUY, close)
        elif short_signal and allow_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close, atr)
            else:
                self._set_brackets(close, atr, is_long=False)
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)

        conversion = self._donchian(int(self.config.conversion_length))
        base = self._donchian(int(self.config.base_length))
        span_b = self._donchian(int(self.config.span_b_length))
        if conversion is not None and base is not None:
            self._lead_1_history.append((conversion + base) / 2.0)
        if span_b is not None:
            self._lead_2_history.append(span_b)
        displacement = int(self.config.displacement)
        lead_1 = self._lead_1_history[0] if len(self._lead_1_history) == displacement else None
        lead_2 = self._lead_2_history[0] if len(self._lead_2_history) == displacement else None

        self._price_average.update_raw(close)
        price_average = float(self._price_average.value) if self._price_average.initialized else None
        self._stochastic.update_raw(high, low, close)
        current_k = float(self._stochastic.value_k) if self._stochastic.initialized else None

        fast = self._macd_fast.update(close)
        slow = self._macd_slow.update(close)
        macd = fast - slow if fast is not None and slow is not None else None
        if macd is not None:
            self._macd_signal.update(macd)

        true_range = high - low
        if self._previous_close is not None:
            true_range = max(true_range, abs(high - self._previous_close), abs(low - self._previous_close))
        atr = self._atr.update(true_range)
        self._previous_close = close

        long_signal = short_signal = False
        if trade:
            long_signal, short_signal = _entry_signals(
                previous_k=self._previous_k,
                current_k=current_k,
                macd=macd,
                close=close,
                moving_average=price_average,
                lead_line_1=lead_1,
                lead_line_2=lead_2,
            )
        if current_k is not None:
            self._previous_k = current_k
        return long_signal, short_signal, atr

    def _donchian(self, length: int) -> float | None:
        if len(self._highs) < length or len(self._lows) < length:
            return None
        highs = list(self._highs)[-length:]
        lows = list(self._lows)[-length:]
        return (max(highs) + min(lows)) / 2.0

    def _set_brackets(self, close: float, atr: float, *, is_long: bool) -> None:
        stop_distance = float(self.config.stop_atr_multiple) * atr
        profit_distance = float(self.config.take_profit_atr_multiple) * atr
        if is_long:
            self._stop_price = close - stop_distance
            self._take_profit_price = close + profit_distance
        else:
            self._stop_price = close + stop_distance
            self._take_profit_price = close - profit_distance

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _brackets_set(self) -> bool:
        return self._stop_price > 0.0 and self._take_profit_price > 0.0

    def _rebuild_brackets(self, *, is_long: bool) -> None:
        """Restart protection: rebuild ATR brackets from the actual average fill.

        Uses the ATR of the last completed bar; without it the position is closed
        through the exit latch instead of being left unprotected.
        """
        atr = self._atr.value
        positions = self._open_positions()
        average = float(positions[0].avg_px_open) if positions else 0.0
        if atr is None or average <= 0.0:
            self._exit_pending = True
            return
        self._set_brackets(average, float(atr), is_long=is_long)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self._clear_brackets()
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        if not self._open_positions():
            self._clear_brackets()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float, atr: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price, atr)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        side, price, atr = pending
        self._set_brackets(price, atr, is_long=side == OrderSide.BUY)
        self._enter(side, price)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _quantity(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._lead_1_history.clear()
        self._lead_2_history.clear()
        self._price_average.reset()
        self._stochastic.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr.reset()
        self._previous_close = None
        self._previous_k = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
