from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import cos, pi, sqrt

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

STRATEGY_SLUG = "ichimoku-hull-macd-mean-reversion"


class _GaussianFourPole:
    """Reproduce the recursive four-pole filter used by the Pine source."""

    def __init__(self, length: int) -> None:
        omega = 2.0 * pi / length
        beta = (1.0 - cos(omega)) / (1.414 ** (2.0 / 3.0) - 1.0)
        self._alpha = -beta + sqrt(beta * beta + 2.0 * beta)
        self._values: deque[float] = deque(maxlen=4)
        self.value = 0.0
        self.comparison = 0.0

    def update(self, close: float) -> None:
        previous_close = getattr(self, "_previous_close", 0.0)
        alpha = self._alpha
        decay = 1.0 - alpha
        history = list(self._values)
        history.extend([0.0] * (4 - len(history)))

        def filtered(source: float) -> float:
            return (
                alpha**4 * source
                + 4.0 * decay * history[0]
                - 6.0 * decay**2 * history[1]
                + 4.0 * decay**3 * history[2]
                - decay**4 * history[3]
            )

        self.value = filtered(close)
        self.comparison = filtered(previous_close)
        self._values.appendleft(self.value)
        self._previous_close = close

    def reset(self) -> None:
        self._values.clear()
        self.value = 0.0
        self.comparison = 0.0
        self._previous_close = 0.0


class _DonchianMid:
    """Return the midpoint of the rolling highest high and lowest low."""

    def __init__(self, length: int) -> None:
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _Ema:
    """Pine-compatible EMA with an SMA seed."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, source: float) -> float | None:
        if self.value is None:
            self._seed.append(source)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * source + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class _Macd:
    """Track the Pine MACD difference and its EMA signal line."""

    def __init__(self, fast_length: int, slow_length: int, signal_length: int) -> None:
        self._fast = _Ema(fast_length)
        self._slow = _Ema(slow_length)
        self._signal = _Ema(signal_length)
        self.value: float | None = None
        self.signal: float | None = None

    def update(self, close: float) -> None:
        fast = self._fast.update(close)
        slow = self._slow.update(close)
        if fast is None or slow is None:
            return
        self.value = fast - slow
        self.signal = self._signal.update(self.value)

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.signal is not None

    def reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._signal.reset()
        self.value = None
        self.signal = None


def _evaluate_signals(
    *,
    gaussian: float,
    gaussian_comparison: float,
    close: float,
    open_price: float,
    confidence: float,
    decision_threshold: float,
    lead_line_1: float,
    lead_line_2: float,
    macd: float,
    macd_signal: float,
    open_profit: float,
    stop_loss_usd: float,
    take_profit_usd: float,
) -> tuple[bool, bool]:
    """Return ``(close_long, enter_long)`` using the exact Pine inequalities.

    ``stop_loss_usd`` is the positive magnitude of the source loss threshold.
    """
    close_long = (
        gaussian < gaussian_comparison
        and close < gaussian_comparison
        and confidence < decision_threshold
    ) or open_profit < -stop_loss_usd or open_profit > take_profit_usd
    enter_long = (
        gaussian > gaussian_comparison
        and confidence > decision_threshold
        and close > gaussian_comparison
        and lead_line_1 > lead_line_2
        and open_price < close
        and macd > macd_signal
    )
    return close_long, enter_long


class IchimokuHullMacdMeanReversionConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    double_hull_period: PositiveInt = 14
    decision_threshold: PositiveFloat = 0.001
    stop_loss_usd: PositiveFloat = 500.0
    take_profit_usd: PositiveFloat = 25000.0
    gaussian_length: PositiveInt = 7
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    lagging_span_2_period: PositiveInt = 52
    displacement: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 60


class IchimokuHullMacdMeanReversion(Strategy):
    """Long-only daily port of FMZ strategy 427728.

    The source names ``double_hull_period`` and ``displacement`` inputs but never
    uses either value in executable signal logic. They remain configurable so the
    complete FMZ preset can be represented without changing its behavior.

    Managed runtime contract (V3): one long netting position sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. The
    source USD open-profit exits are computed from the actual open position
    (``avg_px_open`` and quantity), so they survive a restart; the loss exit
    (``stop_loss_usd``, a positive magnitude) cancels orders and latches
    reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuHullMacdMeanReversionConfig) -> None:
        super().__init__(config)
        if config.stop_loss_usd < 1.0:
            raise ValueError("stop_loss_usd must be >= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._gaussian = _GaussianFourPole(int(config.gaussian_length))
        self._conversion = _DonchianMid(int(config.conversion_period))
        self._base = _DonchianMid(int(config.base_period))
        self._span_2 = _DonchianMid(int(config.lagging_span_2_period))
        self._macd = _Macd(
            int(config.macd_fast_length),
            int(config.macd_slow_length),
            int(config.macd_signal_length),
        )
        self._previous_close: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if self._exit_pending or self._loss_exit_breached(bar.close.as_double()):
            self._run_exit_latch()
            return
        if signals is None or self._has_pending():
            return
        close_long, enter_long = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif enter_long and not is_long:
            self._enter(OrderSide.BUY, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        previous_close = self._previous_close
        self._gaussian.update(close)
        self._conversion.update(bar.high.as_double(), bar.low.as_double())
        self._base.update(bar.high.as_double(), bar.low.as_double())
        self._span_2.update(bar.high.as_double(), bar.low.as_double())
        self._macd.update(close)
        self._previous_close = close
        if (
            previous_close is None
            or previous_close == 0.0
            or self._conversion.value is None
            or self._base.value is None
            or self._span_2.value is None
            or not self._macd.initialized
        ):
            return None
        lead_line_1 = (self._conversion.value + self._base.value) / 2.0
        assert self._macd.value is not None and self._macd.signal is not None
        confidence = (close - previous_close) / previous_close
        return _evaluate_signals(
            gaussian=self._gaussian.value,
            gaussian_comparison=self._gaussian.comparison,
            close=close,
            open_price=bar.open.as_double(),
            confidence=confidence,
            decision_threshold=float(self.config.decision_threshold),
            lead_line_1=lead_line_1,
            lead_line_2=self._span_2.value,
            macd=self._macd.value,
            macd_signal=self._macd.signal,
            open_profit=self._open_profit(close),
            stop_loss_usd=float(self.config.stop_loss_usd),
            take_profit_usd=float(self.config.take_profit_usd),
        )

    def _open_profit(self, close: float) -> float:
        """Open profit of the actual position at ``close`` (0 when flat)."""
        if self.instrument is None:
            return 0.0
        multiplier = float(self.instrument.multiplier)
        total = 0.0
        for position in self._open_positions():
            direction = 1.0 if position.is_long else -1.0
            total += (
                direction
                * (close - float(position.avg_px_open))
                * float(position.quantity)
                * multiplier
            )
        return total

    def _loss_exit_breached(self, close: float) -> bool:
        """Source USD loss exit, from the actual position on the completed bar close."""
        if not self._open_positions():
            return False
        return self._open_profit(close) < -float(self.config.stop_loss_usd)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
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

    # ------------------------------------------------------------ V3 openings

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._gaussian.reset()
        self._conversion.reset()
        self._base.reset()
        self._span_2.reset()
        self._macd.reset()
        self._previous_close = None
        self._exit_pending = False
