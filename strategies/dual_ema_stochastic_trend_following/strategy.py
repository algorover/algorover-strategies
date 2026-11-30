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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-ema-stochastic-trend-following"


class DualEmaStochasticTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 50
    slow_ema_period: PositiveInt = 150
    stoch_k_length: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 3
    stoch_d_length: PositiveInt = 3
    oversold_level: PositiveFloat = 30.0
    overbought_level: PositiveFloat = 70.0
    stop_lookback: PositiveInt = 5
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 160
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class _Ema:
    """First-value-seeded EMA matching Pine ``ta.ema`` recursive behavior."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class DualEmaStochasticTrendFollowing(Strategy):
    """Dual-EMA trend entries with stochastic crosses and price-action brackets.

    This is a bar-based port of FMZ strategy 474964. The source uses daily bars,
    EMA periods 50 and 150, stochastic settings 14/3/3, a five-bar stop, and a
    2:1 reward-to-risk target. Opposite signals reverse the current position.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes the opposite side reduce-only first and opens (with its new bracket)
    only once the strategy is flat with no working orders. A bracket hit, or an
    open position with no known bracket, latches reduce-only closes until the
    strategy is actually flat with no working orders.
    """

    def __init__(self, config: DualEmaStochasticTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float, float] | None = None

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast_ema = _Ema(int(config.fast_ema_period))
        self._slow_ema = _Ema(int(config.slow_ema_period))
        self._highs: deque[float] = deque(maxlen=int(config.stoch_k_length))
        self._lows: deque[float] = deque(maxlen=int(config.stoch_k_length))
        self._raw_stoch: deque[float] = deque(maxlen=int(config.stoch_k_smoothing))
        self._smooth_k: deque[float] = deque(maxlen=int(config.stoch_d_length))
        self._stop_lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._stop_highs: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._previous_k: float | None = None
        self._previous_d: float | None = None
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        # Indicators advance every bar; the bracket check uses the pre-bar levels.
        long_signal, short_signal, stop_reference = self._advance(bar, trade=True)
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_reversal = None

        if self._exit_pending or (
            (is_long or is_short) and self._bracket_breached(high, low, is_long=is_long)
        ):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
                self._clear_brackets()
            return

        if self._has_pending() or (not long_signal and not short_signal):
            return

        if long_signal and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close, stop_reference)
            else:
                self._enter_with_bracket(OrderSide.BUY, close, stop_reference)
        elif short_signal and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close, stop_reference)
            else:
                self._enter_with_bracket(OrderSide.SELL, close, stop_reference)

    def _bracket_breached(self, high: float, low: float, *, is_long: bool) -> bool:
        """Source bracket hit; an open position with no known bracket fails closed."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return True
        return self._bracket_hit(high, low, is_long=is_long)

    def _enter_with_bracket(self, side: OrderSide, close: float, stop_reference: float) -> None:
        self._set_bracket(close, stop_reference, is_long=side == OrderSide.BUY)
        self._enter(side, close)

    def _reverse(self, side: OrderSide, close: float, stop_reference: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, close, stop_reference)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._pending_reversal = None
        side, close, stop_reference = pending
        self._enter_with_bracket(side, close, stop_reference)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float]:
        """Advance indicators and return long, short, and current stop reference."""

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        fast = self._fast_ema.update(close)
        slow = self._slow_ema.update(close)

        self._highs.append(high)
        self._lows.append(low)
        self._stop_highs.append(high)
        self._stop_lows.append(low)

        current_k: float | None = None
        current_d: float | None = None
        if len(self._highs) == int(self.config.stoch_k_length):
            highest = max(self._highs)
            lowest = min(self._lows)
            raw = 0.0 if highest == lowest else 100.0 * (close - lowest) / (highest - lowest)
            self._raw_stoch.append(raw)
        if len(self._raw_stoch) == int(self.config.stoch_k_smoothing):
            current_k = sum(self._raw_stoch) / len(self._raw_stoch)
            self._smooth_k.append(current_k)
        if len(self._smooth_k) == int(self.config.stoch_d_length):
            current_d = sum(self._smooth_k) / len(self._smooth_k)

        crossed_up = (
            current_k is not None
            and current_d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k <= self._previous_d
            and current_k > current_d
        )
        crossed_down = (
            current_k is not None
            and current_d is not None
            and self._previous_k is not None
            and self._previous_d is not None
            and self._previous_k >= self._previous_d
            and current_k < current_d
        )

        long_signal = bool(
            trade
            and fast is not None
            and slow is not None
            and current_k is not None
            and close > fast > slow
            and current_k < float(self.config.oversold_level)
            and crossed_up
        )
        short_signal = bool(
            trade
            and fast is not None
            and slow is not None
            and current_k is not None
            and close < fast < slow
            and current_k > float(self.config.overbought_level)
            and crossed_down
        )

        if current_k is not None and current_d is not None:
            self._previous_k = current_k
            self._previous_d = current_d

        stop_reference = min(self._stop_lows) if long_signal else max(self._stop_highs)
        return long_signal, short_signal, stop_reference

    def _set_bracket(self, close: float, stop: float, *, is_long: bool) -> None:
        risk = close - stop if is_long else stop - close
        self._stop_price = stop
        reward = float(self.config.risk_reward_ratio) * risk
        self._take_profit_price = close + reward if is_long else close - reward

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _quantity(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        assert self.instrument is not None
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
        self._fast_ema.reset()
        self._slow_ema.reset()
        self._highs.clear()
        self._lows.clear()
        self._raw_stoch.clear()
        self._smooth_k.clear()
        self._stop_lows.clear()
        self._stop_highs.clear()
        self._previous_k = None
        self._previous_d = None
        self._exit_pending = False
        self._pending_reversal = None
        self._clear_brackets()
