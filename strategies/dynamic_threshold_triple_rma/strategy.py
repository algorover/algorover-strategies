from __future__ import annotations

from dataclasses import dataclass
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


class _Rma:
    """Pine-compatible running moving average with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.count = 0
        self.seed_sum = 0.0
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.count += 1
            self.seed_sum += value
            if self.count == self.length:
                self.value = self.seed_sum / self.length
            return self.value
        self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class _Rsi:
    """Pine-compatible RSI using RMAs of positive and negative changes."""

    def __init__(self, length: int) -> None:
        self._previous_close: float | None = None
        self._average_gain = _Rma(length)
        self._average_loss = _Rma(length)
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        average_gain = self._average_gain.update(max(change, 0.0))
        average_loss = self._average_loss.update(max(-change, 0.0))
        if average_gain is None or average_loss is None:
            return None
        if average_loss == 0.0:
            self.value = 100.0 if average_gain > 0.0 else 50.0
        elif average_gain == 0.0:
            self.value = 0.0
        else:
            relative_strength = average_gain / average_loss
            self.value = 100.0 - 100.0 / (1.0 + relative_strength)
        return self.value


@dataclass(frozen=True)
class SignalSnapshot:
    """Return structure for one completed bar evaluation."""

    long: bool
    short: bool
    trending: bool
    slow_rma: float


STRATEGY_SLUG = "dynamic-threshold-triple-rma"


class DynamicThresholdTripleRmaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_rma_length: PositiveInt = 9
    mid_rma_length: PositiveInt = 21
    slow_rma_length: PositiveInt = 50
    rsi_length: PositiveInt = 8
    stop_loss_ticks: PositiveFloat = 10.0
    forex_threshold_pct: PositiveFloat = 0.12
    gold_threshold_pct: PositiveFloat = 0.15
    crypto_threshold_pct: PositiveFloat = 0.25
    market_type: str = "FOREX"
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicThresholdTripleRma(Strategy):
    """Triple-RMA crossover strategy with RSI and prior-candle confirmation.

    FMZ strategy 491034 uses one-hour bars, Pine RMA and RSI calculations,
    a fixed tick stop, and the signal-bar slow RMA as its exit limit.
    Thresholds only color the source plots and do not gate entries.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens (arming the new tick stop and slow-RMA
    target) only once flat with no working orders. A stop or target hit, or an
    open position without armed levels, latches a reduce-only exit (open orders
    canceled) until actually flat with no pending orders.
    """

    def __init__(self, config: DynamicThresholdTripleRmaConfig) -> None:
        super().__init__(config)
        if config.market_type not in {"FOREX", "GOLD", "CRYPTO"}:
            raise ValueError("market_type must be FOREX, GOLD, or CRYPTO")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_ticks < 1.0:
            raise ValueError("stop_loss_ticks must be >= 1")
        self.instrument: Instrument | None = None
        self._fast_rma = _Rma(int(config.fast_rma_length))
        self._mid_rma = _Rma(int(config.mid_rma_length))
        self._slow_rma = _Rma(int(config.slow_rma_length))
        self._rsi = _Rsi(int(config.rsi_length))
        self._previous_close: float | None = None
        self._previous_mid_rma: float | None = None
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._pending_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return

        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending:
            self._advance(bar)
            self._drive_exit()
            return
        if (is_long or is_short) and self._exit_hit(bar, is_long=is_long):
            # As in the source, the exit bar does not advance the indicators.
            self._exit_pending = True
            self._drive_exit()
            return

        signal = self._advance(bar)
        if signal is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signal.long:
            if is_short:
                self._reverse(OrderSide.BUY, close, signal.slow_rma)
            elif is_long:
                self._arm_bracket(OrderSide.BUY, close, signal.slow_rma)
            else:
                self._arm_bracket(OrderSide.BUY, close, signal.slow_rma)
                self._enter(OrderSide.BUY, close)
        elif signal.short:
            if is_long:
                self._reverse(OrderSide.SELL, close, signal.slow_rma)
            elif is_short:
                self._arm_bracket(OrderSide.SELL, close, signal.slow_rma)
            else:
                self._arm_bracket(OrderSide.SELL, close, signal.slow_rma)
                self._enter(OrderSide.SELL, close)

    def _drive_exit(self) -> None:
        """Cancel orders and close reduce-only until flat with no pending orders."""
        instrument_id = self.config.instrument_id
        self._clear_bracket()
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, signal_close: float, slow_rma: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._clear_bracket()
        self._pending_entry = (side, signal_close, slow_rma)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if not self.portfolio.is_flat(self.config.instrument_id) or self._has_pending():
            return
        self._pending_entry = None
        side, signal_close, slow_rma = pending
        self._arm_bracket(side, signal_close, slow_rma)
        self._enter(side, signal_close)

    def _threshold(self) -> float:
        if self.config.market_type == "FOREX":
            return float(self.config.forex_threshold_pct)
        if self.config.market_type == "GOLD":
            return float(self.config.gold_threshold_pct)
        return float(self.config.crypto_threshold_pct)

    def _advance_values(self, close: float, high: float, low: float) -> SignalSnapshot | None:
        previous_close = self._previous_close
        previous_mid = self._previous_mid_rma
        previous_high = self._previous_high
        previous_low = self._previous_low

        fast = self._fast_rma.update(close)
        mid = self._mid_rma.update(close)
        slow = self._slow_rma.update(close)
        rsi = self._rsi.update(close)

        self._previous_close = close
        self._previous_mid_rma = mid
        self._previous_high = high
        self._previous_low = low
        if None in (fast, mid, slow, rsi, previous_close, previous_mid, previous_high, previous_low):
            return None

        bullish = fast > mid > slow
        bearish = fast < mid < slow
        crossed_above = close > mid and previous_close <= previous_mid
        crossed_below = close < mid and previous_close >= previous_mid
        long_signal = bullish and crossed_above and rsi > 50.0 and close > previous_high
        short_signal = bearish and crossed_below and rsi < 50.0 and close < previous_low
        distance_pct = abs(fast - mid) / mid * 100.0 if mid != 0.0 else 0.0
        return SignalSnapshot(
            long=long_signal,
            short=short_signal,
            trending=distance_pct >= self._threshold(),
            slow_rma=slow,
        )

    def _advance(self, bar: Bar) -> SignalSnapshot | None:
        return self._advance_values(
            bar.close.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
        )

    def _arm_bracket(self, side: OrderSide, signal_close: float, slow_rma: float) -> None:
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        stop_distance = float(self.config.stop_loss_ticks) * tick_size
        self._bracket_side = side
        self._take_profit_price = slow_rma
        self._stop_price = signal_close - stop_distance if side == OrderSide.BUY else signal_close + stop_distance

    def _exit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        if self._bracket_side is None:
            # An open position without armed levels (e.g. after restart) fails closed.
            return True
        high = bar.high.as_double()
        low = bar.low.as_double()
        if is_long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_bracket(self) -> None:
        self._bracket_side = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            self._clear_bracket()
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def on_stop(self) -> None:
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
