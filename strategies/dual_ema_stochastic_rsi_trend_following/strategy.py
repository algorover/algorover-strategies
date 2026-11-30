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


def _entry_signals(
    previous_fast: float,
    previous_slow: float,
    fast: float,
    slow: float,
    stochastic_k: float,
    oversold: float,
    overbought: float,
) -> tuple[bool, bool]:
    """Return the source-compatible long and short entry signals."""
    crossed_above = previous_fast <= previous_slow and fast > slow
    crossed_below = previous_fast >= previous_slow and fast < slow
    return (
        crossed_above and stochastic_k < oversold,
        crossed_below and stochastic_k > overbought,
    )


STRATEGY_SLUG = "dual-ema-stochastic-rsi-trend-following"


def _stop_hit(*, is_long: bool, avg_entry_price: float | None, low: float, high: float,
              stop_loss_pct: float) -> bool:
    """Percent stop from the actual average fill; an unknown entry price fails closed.

    Compared scaled by 100 so an exact boundary touch is not missed by float rounding.
    """
    if avg_entry_price is None or avg_entry_price <= 0.0:
        return True
    if is_long:
        return low * 100.0 <= avg_entry_price * (100.0 - stop_loss_pct)
    return high * 100.0 >= avg_entry_price * (100.0 + stop_loss_pct)


class _SignalEngine:
    """Calculate the two EMAs and the smoothed stochastic RSI from closes."""

    def __init__(
        self,
        *,
        ema_fast_period: int,
        ema_slow_period: int,
        rsi_period: int,
        stochastic_rsi_period: int,
        stochastic_smoothing_period: int,
        oversold: float,
        overbought: float,
    ) -> None:
        self._fast_alpha = 2.0 / (ema_fast_period + 1.0)
        self._slow_alpha = 2.0 / (ema_slow_period + 1.0)
        self._rsi_period = rsi_period
        self._stochastic_rsi_period = stochastic_rsi_period
        self._stochastic_smoothing_period = stochastic_smoothing_period
        self._oversold = oversold
        self._overbought = overbought
        self._fast: float | None = None
        self._slow: float | None = None
        self._previous_close: float | None = None
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._rsi_values: deque[float] = deque(maxlen=stochastic_rsi_period)
        self._raw_values: deque[float] = deque(maxlen=stochastic_smoothing_period)
        self._k_values: deque[float] = deque(maxlen=stochastic_smoothing_period)
        self.stochastic_d: float | None = None

    def update(self, close: float) -> tuple[bool, bool] | None:
        """Consume one close and return signals once stochastic K is available."""
        previous_fast = self._fast
        previous_slow = self._slow
        if self._fast is None or self._slow is None:
            self._fast = close
            self._slow = close
        else:
            self._fast += self._fast_alpha * (close - self._fast)
            self._slow += self._slow_alpha * (close - self._slow)

        rsi = self._update_rsi(close)
        if rsi is None:
            return None
        self._rsi_values.append(rsi)
        if len(self._rsi_values) < self._stochastic_rsi_period:
            return None
        lowest = min(self._rsi_values)
        highest = max(self._rsi_values)
        denominator = max(highest - lowest, 1e-10)
        self._raw_values.append((rsi - lowest) / denominator * 100.0)
        if len(self._raw_values) < self._stochastic_smoothing_period:
            return None
        stochastic_k = sum(self._raw_values) / self._stochastic_smoothing_period
        self._k_values.append(stochastic_k)
        if len(self._k_values) == self._stochastic_smoothing_period:
            self.stochastic_d = sum(self._k_values) / self._stochastic_smoothing_period
        if previous_fast is None or previous_slow is None:
            return False, False
        return _entry_signals(
            previous_fast,
            previous_slow,
            self._fast,
            self._slow,
            stochastic_k,
            self._oversold,
            self._overbought,
        )

    def _update_rsi(self, close: float) -> float | None:
        """Update Wilder RSI and return its 0-100 value after initialization."""
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._rsi_period:
                return None
            self._average_gain = sum(self._seed_gains) / self._rsi_period
            self._average_loss = sum(self._seed_losses) / self._rsi_period
        else:
            self._average_gain = (
                self._average_gain * (self._rsi_period - 1) + gain
            ) / self._rsi_period
            self._average_loss = (
                self._average_loss * (self._rsi_period - 1) + loss
            ) / self._rsi_period
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class DualEmaStochasticRsiTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 9
    ema_slow_period: PositiveInt = 21
    rsi_period: PositiveInt = 14
    stochastic_rsi_period: PositiveInt = 14
    stochastic_smoothing_period: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class DualEmaStochasticRsiTrendFollowing(Strategy):
    """Reverse on filtered EMA crossovers from the FMZ 481394 source.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes the opposite side reduce-only first and opens only once the strategy
    is flat with no working orders. A ``stop_loss_pct`` stop from the actual
    average fill, checked on completed bars, latches a reduce-only exit until
    flat with no working orders.
    """

    def __init__(self, config: DualEmaStochasticRsiTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.ema_fast_period >= config.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        if config.oversold >= config.overbought or config.overbought > 100.0:
            raise ValueError("thresholds must satisfy oversold < overbought <= 100")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = self._new_signal_engine()

    def _new_signal_engine(self) -> _SignalEngine:
        """Return a fresh indicator state using the configured source parameters."""
        return _SignalEngine(
            ema_fast_period=int(self.config.ema_fast_period),
            ema_slow_period=int(self.config.ema_slow_period),
            rsi_period=int(self.config.rsi_period),
            stochastic_rsi_period=int(self.config.stochastic_rsi_period),
            stochastic_smoothing_period=int(self.config.stochastic_smoothing_period),
            oversold=float(self.config.oversold),
            overbought=float(self.config.overbought),
        )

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
            self._signals.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._signals.update(bar.close.as_double())
        # A reversal that could not open before this bar is stale; this bar decides.
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if self._exit_pending or ((is_long or is_short) and self._stop_required(bar, is_long)):
            self._exit_pending = True
            self.cancel_all_orders(instrument_id)
            if not self.portfolio.is_flat(instrument_id):
                self.close_all_positions(instrument_id, reduce_only=True)
            elif not self._has_pending():
                self._exit_pending = False
            return
        if signals is None or self._has_pending():
            return
        long_signal, short_signal = signals
        close = bar.close.as_double()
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

    def _stop_required(self, bar: Bar, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return _stop_hit(
            is_long=is_long,
            avg_entry_price=avg,
            low=bar.low.as_double(),
            high=bar.high.as_double(),
            stop_loss_pct=float(self.config.stop_loss_pct),
        )

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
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
        side, price = pending
        self._enter(side, price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        """Submit one market entry sized through the managed exposure contract."""
        quantity = self._entry_quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _entry_quantity(self, price: float) -> Quantity | None:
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
        self._signals = self._new_signal_engine()
        self._exit_pending = False
        self._pending_reversal = None
