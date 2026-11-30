from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy


def alma_cross_signal(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    histogram: float,
    previous_histogram: float,
) -> str | None:
    """Return the PineScript entry action for the completed bar."""
    if previous_fast <= previous_slow and fast > slow and histogram > previous_histogram:
        return "ENTER_LONG"
    if previous_fast >= previous_slow and fast < slow and histogram < previous_histogram:
        return "ENTER_SHORT"
    return None


def protective_exit_signal(
    position: str,
    entry_price: float,
    close: float,
    high: float,
    low: float,
    take_profit_long: float,
    stop_loss_long: float,
    take_profit_short: float,
    stop_loss_short: float,
) -> str | None:
    """Evaluate the source strategy's price-distance exits on a completed bar."""
    if position == "LONG":
        stop_price = entry_price - close * stop_loss_long
        target_price = entry_price + close * take_profit_long
        if low <= stop_price:
            return "EXIT_LONG_STOP"
        if high >= target_price:
            return "EXIT_LONG_TARGET"
    elif position == "SHORT":
        stop_price = entry_price + close * stop_loss_short
        target_price = entry_price - close * take_profit_short
        if high >= stop_price:
            return "EXIT_SHORT_STOP"
        if low <= target_price:
            return "EXIT_SHORT_TARGET"
    return None


class _Alma:
    """Calculate PineScript ALMA values from a fixed close-price window."""

    def __init__(self, period: int, offset: float, sigma: float) -> None:
        if period < 1:
            raise ValueError("ALMA period must be positive")
        if sigma <= 0.0:
            raise ValueError("ALMA sigma must be positive")
        self.period = period
        self.values: deque[float] = deque(maxlen=period)
        center = offset * (period - 1)
        width = period / sigma
        weights = [exp(-((index - center) ** 2) / (2.0 * width * width)) for index in range(period)]
        weight_sum = sum(weights)
        self.weights = tuple(weight / weight_sum for weight in weights)

    @property
    def initialized(self) -> bool:
        return len(self.values) == self.period

    @property
    def value(self) -> float:
        return sum(value * weight for value, weight in zip(self.values, self.weights, strict=True))

    def update_raw(self, value: float) -> None:
        self.values.append(value)

    def reset(self) -> None:
        self.values.clear()


class _MacdHistogram:
    """Calculate the EMA-based MACD histogram used by the source strategy."""

    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self.histogram = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, value: float) -> None:
        self.fast.update_raw(value)
        self.slow.update_raw(value)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)
        if self.signal.initialized:
            self.histogram = self.line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self.histogram = 0.0


STRATEGY_SLUG = "full-crypto-swing-alma-cross-macd"


class FullCryptoSwingAlmaCrossMacdConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ ALMA cross and MACD strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_alma_length: PositiveInt = 20
    slow_alma_length: PositiveInt = 40
    alma_offset: float = 0.9
    alma_sigma: PositiveFloat = 5.0
    macd_fast_length: PositiveInt = 6
    macd_slow_length: PositiveInt = 25
    macd_signal_length: PositiveInt = 9
    take_profit_long: PositiveFloat = 2.0
    stop_loss_long: PositiveFloat = 0.2
    take_profit_short: PositiveFloat = 0.05
    stop_loss_short: PositiveFloat = 1.0
    use_heikin_ashi: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 5000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.128638
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.155
    warmup_days: PositiveInt = 3


class FullCryptoSwingAlmaCrossMacd(Strategy):
    """Bar-based migration of FMZ strategy 434285.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The legacy
    fixed 0.01 BTC ``order_quantity`` maps to ``order_fraction`` at the
    benchmark median price. A reversal closes reduce-only first (instead of one
    double-size order) and opens the new side only once flat with no working
    orders; a same-side signal while positioned is ignored (Pine pyramiding 0).
    The source price-distance exits are kept; because the default short stop
    sits about 100% away, a ``stop_loss_pct`` stop from the actual average fill
    is added for both sides. Stop exits cancel orders and latch reduce-only
    closes until actually flat. After a restart the source exits are anchored
    at ``avg_px_open``.
    """

    def __init__(self, config: FullCryptoSwingAlmaCrossMacdConfig) -> None:
        super().__init__(config)
        if config.fast_alma_length >= config.slow_alma_length:
            raise ValueError("Fast ALMA length must be less than slow ALMA length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("MACD fast length must be less than slow length")
        if not 0.0 <= config.alma_offset <= 1.0:
            raise ValueError("ALMA offset must be between zero and one")
        if config.stop_loss_long < 0.001 or config.stop_loss_short < 0.001:
            raise ValueError("stop_loss_long and stop_loss_short must be >= 0.001")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.fast_alma = _Alma(config.fast_alma_length, config.alma_offset, config.alma_sigma)
        self.slow_alma = _Alma(config.slow_alma_length, config.alma_offset, config.alma_sigma)
        self.macd = _MacdHistogram(
            config.macd_fast_length,
            config.macd_slow_length,
            config.macd_signal_length,
        )
        self.previous_fast: float | None = None
        self.previous_slow: float | None = None
        self.previous_histogram: float | None = None
        self.entry_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        action = self._process_bar(bar, trade=True)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._pending_reversal = None
        position = self._position()
        is_long = position == "LONG"
        is_short = position == "SHORT"
        if position != "FLAT" and self.entry_price is None:
            # No recorded entry (restart): anchor the source exits at the actual fill.
            average = self._average_fill()
            self.entry_price = average if average > 0.0 else None
        loss_stop = position != "FLAT" and self._loss_stop_hit(
            long=is_long, high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or loss_stop:
            self._run_exit_latch(is_long, is_short)
            self.entry_price = None
            return
        if action is None or self._has_pending():
            return

        close = bar.close.as_double()
        if position != "FLAT" and self.entry_price is not None:
            exit_action = protective_exit_signal(
                position,
                self.entry_price,
                close,
                bar.high.as_double(),
                bar.low.as_double(),
                self.config.take_profit_long,
                self.config.stop_loss_long,
                self.config.take_profit_short,
                self.config.stop_loss_short,
            )
            if exit_action is not None:
                if exit_action.endswith("_STOP"):
                    self._run_exit_latch(is_long, is_short)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self.entry_price = None
                return

        if action == "ENTER_LONG":
            if is_short:
                self._reverse(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
        elif action == "ENTER_SHORT":
            if is_long:
                self._reverse(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)

    def _process_bar(self, bar: Bar, *, trade: bool) -> str | None:
        """Update indicators; return the entry action ("" for none) once tradable."""
        close = bar.close.as_double()
        source = (
            (bar.open.as_double() + bar.high.as_double() + bar.low.as_double() + close) / 4.0
            if self.config.use_heikin_ashi
            else close
        )
        self.fast_alma.update_raw(source)
        self.slow_alma.update_raw(source)
        self.macd.update_raw(source)
        if not self.fast_alma.initialized or not self.slow_alma.initialized or not self.macd.initialized:
            return None

        fast = self.fast_alma.value
        slow = self.slow_alma.value
        histogram = self.macd.histogram
        previous_fast = self.previous_fast
        previous_slow = self.previous_slow
        previous_histogram = self.previous_histogram
        self.previous_fast = fast
        self.previous_slow = slow
        self.previous_histogram = histogram
        if not trade or previous_fast is None or previous_slow is None or previous_histogram is None:
            return None
        action = alma_cross_signal(
            previous_fast,
            previous_slow,
            fast,
            slow,
            histogram,
            previous_histogram,
        )
        return action or ""

    def _position(self) -> str:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "LONG"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "SHORT"
        return "FLAT"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    # ------------------------------------------------------------ risk exits

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    def _loss_stop_hit(self, *, long: bool, high: float, low: float) -> bool:
        """Percent stop from the actual average fill; fails closed without a fill price."""
        average = self._average_fill()
        if average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if long:
            return low * 100.0 <= average * (100.0 - pct)
        return high * 100.0 >= average * (100.0 + pct)

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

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

    def _enter(self, side: OrderSide, reference_price: float) -> None:
        quantity = self._qty(reference_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_price = reference_price

    def _qty(self, price: float) -> Quantity | None:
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.fast_alma.reset()
        self.slow_alma.reset()
        self.macd.reset()
        self.previous_fast = None
        self.previous_slow = None
        self.previous_histogram = None
        self.entry_price = None
        self._pending_reversal = None
        self._exit_pending = False
