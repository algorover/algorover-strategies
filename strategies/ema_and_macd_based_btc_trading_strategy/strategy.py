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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-and-macd-based-btc-trading-strategy"
MIN_DISTANCE = 0.01


@dataclass(frozen=True)
class SignalState:
    long: bool
    short: bool


def evaluate_signals(
    *,
    diff: float,
    previous_diff: float,
    second_previous_diff: float,
    macd: float,
    previous_macd: float,
    signal: float,
    previous_signal: float,
    position: int,
    entry_price: float,
    close: float,
    ema_diff_threshold: float,
    macd_threshold: float,
    target_validity_threshold: float,
) -> SignalState:
    """Return the two FMZ entry conditions for one completed bar."""
    macd_long = (
        macd < -macd_threshold
        and signal < -macd_threshold
        and previous_macd <= previous_signal
        and macd > signal
    )
    macd_short = (
        macd > macd_threshold
        and signal > macd_threshold
        and previous_macd >= previous_signal
        and macd < signal
    )
    long_reversal = (
        position < 0
        and close < entry_price - target_validity_threshold
        and macd_long
    )
    long_from_flat = (
        position == 0
        and diff < -ema_diff_threshold
        and diff > previous_diff
        and previous_diff < second_previous_diff
        and macd_long
    )
    short_reversal = (
        position > 0
        and close > entry_price + target_validity_threshold
        and macd_short
    )
    short_from_flat = (
        position == 0
        and diff > ema_diff_threshold
        and diff < previous_diff
        and previous_diff > second_previous_diff
        and macd_short
    )
    return SignalState(
        long=long_reversal or long_from_flat,
        short=short_reversal or short_from_flat,
    )


class EmaAndMacdBasedBtcTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 18
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    ema_diff_threshold: PositiveFloat = 8.0
    macd_threshold: PositiveFloat = 80.0
    target_validity_threshold: PositiveFloat = 65.0
    take_profit_distance: PositiveFloat = 120.0
    stop_loss_distance: PositiveFloat = 650.0
    warmup_days: PositiveInt = 7
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class EmaAndMacdBasedBtcTradingStrategy(Strategy):
    """Trade EMA-distance turns confirmed by extreme MACD signal crosses.

    The source uses contrarian direction: a deeply negative bullish MACD cross
    opens long, while a deeply positive bearish cross opens short. Open
    positions may reverse after moving favorably by the validity distance.
    Profit exits use the completed-bar close and stops use the bar range.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. The existing fixed-distance
    stop/target from the entry signal close is kept as the loss exit; a hit
    cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaAndMacdBasedBtcTradingStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_distance < MIN_DISTANCE or config.take_profit_distance < MIN_DISTANCE:
            raise ValueError("stop_loss_distance and take_profit_distance must be >= 0.01")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        if config.macd_fast_period >= config.macd_slow_period:
            raise ValueError("macd_fast_period must be less than macd_slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._price_ema = ExponentialMovingAverage(int(config.ema_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_period))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_period))
        self._macd_signal = SimpleMovingAverage(int(config.macd_signal_period))
        self._diff_history: list[float] = []
        self._previous_macd: float | None = None
        self._previous_signal: float | None = None
        self._entry_price = 0.0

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
        state = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if not self._exit_pending and (is_long or is_short) and self._entry_price <= 0.0:
            # Restart without a recorded entry: rebuild the stop from the actual average fill.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._entry_price = average
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            return
        if state is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()

        if is_long and self._entry_price > 0.0:
            stop = self._entry_price - float(self.config.stop_loss_distance)
            target = self._entry_price + float(self.config.take_profit_distance)
            if low <= stop or close > target:
                self._entry_price = 0.0
                self._run_exit_latch(is_long, is_short)
                return
        if is_short and self._entry_price > 0.0:
            stop = self._entry_price + float(self.config.stop_loss_distance)
            target = self._entry_price - float(self.config.take_profit_distance)
            if high >= stop or close < target:
                self._entry_price = 0.0
                self._run_exit_latch(is_long, is_short)
                return
        if self._has_pending():
            return
        if state.long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif state.short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> SignalState | None:
        close = bar.close.as_double()
        self._price_ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not all(
            indicator.initialized
            for indicator in (self._price_ema, self._macd_fast, self._macd_slow)
        ):
            return None

        diff = close - float(self._price_ema.value)
        self._diff_history.append(diff)
        if len(self._diff_history) > 3:
            self._diff_history.pop(0)
        macd = (float(self._macd_fast.value) - float(self._macd_slow.value)) * 3.0
        self._macd_signal.update_raw(macd)
        if not self._macd_signal.initialized:
            return None
        signal = float(self._macd_signal.value)
        previous_macd = self._previous_macd
        previous_signal = self._previous_signal
        self._previous_macd = macd
        self._previous_signal = signal
        if previous_macd is None or previous_signal is None or len(self._diff_history) < 3:
            return None
        if not trade:
            return None

        position = 0
        if self.portfolio.is_net_long(self.config.instrument_id):
            position = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            position = -1
        return evaluate_signals(
            diff=self._diff_history[-1],
            previous_diff=self._diff_history[-2],
            second_previous_diff=self._diff_history[-3],
            macd=macd,
            previous_macd=previous_macd,
            signal=signal,
            previous_signal=previous_signal,
            position=position,
            entry_price=self._entry_price,
            close=close,
            ema_diff_threshold=float(self.config.ema_diff_threshold),
            macd_threshold=float(self.config.macd_threshold),
            target_validity_threshold=float(self.config.target_validity_threshold),
        )

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self._entry_price = price
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
