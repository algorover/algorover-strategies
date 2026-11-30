from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-bollinger-momentum-trend"


class MacdBollingerMomentumTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source MACD and Bollinger crossover strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 8
    slow_length: PositiveInt = 21
    ma_type: PositiveInt = 1
    bb_length: PositiveInt = 40
    bb_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 61
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.000653145
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00079


class _MovingAverage:
    """Incremental implementation of the four moving averages exposed by Pine."""

    def __init__(self, period: int, ma_type: int) -> None:
        if ma_type not in (1, 2, 3, 4):
            raise ValueError("ma_type must be between 1 and 4")
        self.period = period
        self.ma_type = ma_type
        self.values: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self._ema_alpha = 2.0 / (period + 1.0)

    def update(self, value: float) -> float | None:
        if self.ma_type == 2 and self.value is not None:
            self.value = self._ema_alpha * value + (1.0 - self._ema_alpha) * self.value
            return self.value

        self.values.append(value)
        if len(self.values) < self.period:
            return None
        if self.ma_type in (1, 2):
            self.value = sum(self.values) / self.period
        elif self.ma_type == 3:
            denominator = self.period * (self.period + 1) / 2.0
            self.value = sum(weight * item for weight, item in enumerate(self.values, 1)) / denominator
        else:
            mean_x = (self.period - 1) / 2.0
            mean_y = sum(self.values) / self.period
            numerator = sum((index - mean_x) * (item - mean_y) for index, item in enumerate(self.values))
            denominator = sum((index - mean_x) ** 2 for index in range(self.period))
            slope = numerator / denominator if denominator else 0.0
            intercept = mean_y - slope * mean_x
            self.value = intercept + slope * (self.period - 1)
        return self.value

    def reset(self) -> None:
        self.values.clear()
        self.value = None


class _MacdBands:
    """MACD series and population-deviation bands with crossover state."""

    def __init__(
        self,
        fast_length: int,
        slow_length: int,
        ma_type: int,
        bb_length: int,
        bb_multiplier: float,
    ) -> None:
        self.fast = _MovingAverage(fast_length, ma_type)
        self.slow = _MovingAverage(slow_length, ma_type)
        self.bb_length = bb_length
        self.bb_multiplier = bb_multiplier
        self.macd_values: deque[float] = deque(maxlen=bb_length)
        self.previous_macd: float | None = None
        self.previous_upper: float | None = None
        self.previous_lower: float | None = None

    def update(self, close: float) -> OrderSide | None:
        fast = self.fast.update(close)
        slow = self.slow.update(close)
        if fast is None or slow is None:
            return None

        macd = fast - slow
        self.macd_values.append(macd)
        if len(self.macd_values) < self.bb_length:
            return None

        basis = sum(self.macd_values) / self.bb_length
        variance = sum((value - basis) ** 2 for value in self.macd_values) / self.bb_length
        deviation = self.bb_multiplier * sqrt(variance)
        upper = basis + deviation
        lower = basis - deviation
        side = self.signal_side(
            previous_macd=self.previous_macd,
            previous_upper=self.previous_upper,
            previous_lower=self.previous_lower,
            current_macd=macd,
            current_upper=upper,
            current_lower=lower,
        )
        self.previous_macd = macd
        self.previous_upper = upper
        self.previous_lower = lower
        return side

    @staticmethod
    def signal_side(
        *,
        previous_macd: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        current_macd: float,
        current_upper: float,
        current_lower: float,
    ) -> OrderSide | None:
        """Return the source order side, with the later short rule taking priority."""
        if previous_macd is None or previous_upper is None or previous_lower is None:
            return None
        long_signal = current_macd > current_lower and previous_macd <= previous_lower
        short_signal = current_macd < current_upper and previous_macd >= previous_upper
        if short_signal:
            return OrderSide.SELL
        return OrderSide.BUY if long_signal else None

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.macd_values.clear()
        self.previous_macd = None
        self.previous_upper = None
        self.previous_lower = None


class MacdBollingerMomentumTrend(Strategy):
    """Reverse between long and short positions on MACD-band crossovers.

    Managed runtime contract (Strategy Refactor V3): the legacy fixed ``trade_size`` is
    replaced by the shared capital-fraction decision with the Runtime exposure snapshot.
    A reversal closes the opposite position reduce-only first and opens only once flat
    with nothing pending. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price, then latches (cancel open orders, keep closing) until flat with nothing pending;
    no entry on that path.
    """

    def __init__(self, config: MacdBollingerMomentumTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.indicator = _MacdBands(
            fast_length=config.fast_length,
            slow_length=config.slow_length,
            ma_type=config.ma_type,
            bb_length=config.bb_length,
            bb_multiplier=config.bb_multiplier,
        )
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self.indicator.update(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        side = self.indicator.update(close)
        # A reversal that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        if self._risk_exit(bar):
            return
        if side is None:
            return
        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long and side == OrderSide.BUY) or (is_short and side == OrderSide.SELL):
            return
        if is_long or is_short:
            self._reverse(side, close)
            return
        self._enter(side, close)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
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

    def on_position_closed(self, event) -> None:
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _risk_exit(self, bar: Bar) -> bool:
        """Run the percent stop and exit latch; True while the exit is still in progress."""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            return self._latch_exit(in_position)
        return False

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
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
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self._exit_pending = False
        self._deferred_entry = None
