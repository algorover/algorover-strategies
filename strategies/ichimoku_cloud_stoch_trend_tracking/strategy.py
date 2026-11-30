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
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-cloud-stoch-trend-tracking"


class IchimokuCloudStochTrendTrackingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 20
    smooth_k: PositiveInt = 5
    smooth_d: PositiveInt = 3
    overbought_threshold: PositiveFloat = 25.0
    oversold_threshold: PositiveFloat = 65.0
    profit_ticks: PositiveInt = 1800
    stop_ticks: PositiveInt = 1200
    conversion_length: PositiveInt = 9
    base_length: PositiveInt = 26
    leading_span_b_length: PositiveInt = 52
    displacement: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39
    warmup_days: PositiveInt = 4


def ichimoku_stoch_signals(
    previous_k: float,
    previous_d: float,
    current_k: float,
    current_d: float,
    close: float,
    trend: float,
    overbought_threshold: float,
    oversold_threshold: float,
) -> tuple[bool, bool]:
    """Return the source long and short conditions for two completed bars."""
    crossed_above = previous_k <= previous_d and current_k > current_d
    crossed_below = previous_k >= previous_d and current_k < current_d
    long_signal = crossed_above and current_k < oversold_threshold and close > trend
    short_signal = crossed_below and current_k > overbought_threshold and close < trend
    return long_signal, short_signal


class IchimokuCloudStochTrendTracking(Strategy):
    """Track trend with an Ichimoku midpoint cloud and smoothed stochastic crosses.

    The FMZ source uses one-hour bars. Its take-profit and stop-loss inputs are
    distances in instrument ticks, so this port converts them with the
    instrument price increment when each market entry is submitted.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. Source tick
    brackets are checked on completed bars; a hit cancels orders and latches
    reduce-only closes until actually flat. After a restart without bracket
    state they are rebuilt from the actual average fill.
    """

    def __init__(self, config: IchimokuCloudStochTrendTrackingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_ticks < 1 or config.profit_ticks < 1:
            raise ValueError("stop_ticks and profit_ticks must be >= 1")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_length),
            int(config.smooth_d),
            int(config.smooth_k),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        cloud_window = max(
            int(config.conversion_length),
            int(config.base_length),
            int(config.leading_span_b_length),
        )
        self._highs: deque[float] = deque(maxlen=cloud_window)
        self._lows: deque[float] = deque(maxlen=cloud_window)
        self._trend: float | None = None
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

        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._restore_brackets_if_missing()

        if self._exit_pending or (
            (is_long or is_short) and self._bracket_hit(high, low, is_long=is_long)
        ):
            self._advance(bar, trade=False)
            self._clear_brackets()
            self._run_exit_latch()
            return

        long_signal, short_signal = self._advance(bar, trade=True)
        if self._has_pending() or (not long_signal and not short_signal):
            return

        if long_signal and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_signal and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._stoch.update_raw(high, low, close)

        trend = self._update_trend()
        if not self._stoch.initialized or trend is None:
            return False, False

        current_k = float(self._stoch.value_k)
        current_d = float(self._stoch.value_d)
        long_signal = short_signal = False
        if trade and self._previous_k is not None and self._previous_d is not None:
            long_signal, short_signal = ichimoku_stoch_signals(
                self._previous_k,
                self._previous_d,
                current_k,
                current_d,
                close,
                trend,
                float(self.config.overbought_threshold),
                float(self.config.oversold_threshold),
            )
        self._previous_k = current_k
        self._previous_d = current_d
        return long_signal, short_signal

    def _update_trend(self) -> float | None:
        span_b_length = int(self.config.leading_span_b_length)
        if len(self._highs) < span_b_length:
            return None
        conversion = self._midpoint(int(self.config.conversion_length))
        base = self._midpoint(int(self.config.base_length))
        leading_span_a = (conversion + base) / 2.0
        leading_span_b = self._midpoint(span_b_length)
        source = (leading_span_a + leading_span_b) / 2.0
        alpha = 2.0 / (int(self.config.displacement) + 1.0)
        self._trend = source if self._trend is None else alpha * source + (1.0 - alpha) * self._trend
        return self._trend

    def _midpoint(self, length: int) -> float:
        highs = list(self._highs)[-length:]
        lows = list(self._lows)[-length:]
        return (max(highs) + min(lows)) / 2.0

    def _set_brackets(self, price: float, *, is_long: bool) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        profit_distance = int(self.config.profit_ticks) * tick_size
        stop_distance = int(self.config.stop_ticks) * tick_size
        if is_long:
            self._take_profit_price = price + profit_distance
            self._stop_price = price - stop_distance
        else:
            self._take_profit_price = price - profit_distance
            self._stop_price = price + stop_distance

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

    def _restore_brackets_if_missing(self) -> None:
        """Rebuild tick brackets from the actual average fill after a restart."""
        if self._stop_price > 0.0 and self._take_profit_price > 0.0:
            return
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0 and (position.is_long or position.is_short):
                self._set_brackets(average, is_long=bool(position.is_long))
                return

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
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
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._quantity(price)
        if quantity is None:
            return False
        # Source brackets: tick distances from the signal close, frozen at entry.
        self._set_brackets(price, is_long=side == OrderSide.BUY)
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
        self._stoch.reset()
        self._highs.clear()
        self._lows.clear()
        self._trend = None
        self._previous_k = None
        self._previous_d = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
