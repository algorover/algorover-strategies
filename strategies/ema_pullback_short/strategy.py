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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-pullback-short"


def _source_entry_signal(
    opens: list[float],
    closes: list[float],
    ema_values: list[float],
    pullback_candles: int,
    engulfing_candles: int,
) -> bool:
    """Evaluate the Pine loops exactly, including their last-iteration semantics."""
    required = max(2, pullback_candles + 1, engulfing_candles + 1)
    if len(opens) < required or len(closes) < required or len(ema_values) < 2:
        return False

    # The source calls this bearish_impulse, but Pine crossover is upward.
    bearish_impulse = closes[-2] <= ema_values[-2] and closes[-1] > ema_values[-1]

    # Each Pine loop overwrites its flag, so only the final iteration survives.
    pullback_condition = closes[-(pullback_candles + 1)] > closes[-pullback_candles]
    engulfing_condition = (
        closes[-(engulfing_candles + 1)] < opens[-(engulfing_candles + 1)]
        and closes[-engulfing_candles] > opens[-engulfing_candles]
    )
    return bearish_impulse and pullback_condition and engulfing_condition


class EmaPullbackShortConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 50
    pullback_candles: PositiveInt = 3
    engulfing_candles: PositiveInt = 1
    stop_loss_atr: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class EmaPullbackShort(Strategy):
    """One-minute short entry strategy ported from FMZ strategy 439183.

    The source enters short on an upward close/EMA crossover because it uses
    Pine ``crossover`` despite naming the condition bearish. Its pullback and
    engulfing loops overwrite their flags on every iteration, making only the
    last configured offset effective. The source exit is guarded by a prior
    positive position size; a short position is negative, so that stop never
    activates, so ``stop_loss_atr`` stays inert and the short is otherwise held
    until the strategy stops.

    Managed runtime contract: one short at a time, opened only when flat with no
    working orders and sized by the shared capital-fraction decision against the
    Runtime exposure snapshot. Because the source has no working loss exit, a
    ``stop_loss_pct`` stop is measured from the actual average fill on completed
    bars (short: high); a hit, or an open position without a usable average
    fill, cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: EmaPullbackShortConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        history_size = max(
            2,
            int(config.pullback_candles) + 1,
            int(config.engulfing_candles) + 1,
        )
        self._opens: deque[float] = deque(maxlen=history_size)
        self._closes: deque[float] = deque(maxlen=history_size)
        self._ema_values: deque[float] = deque(maxlen=2)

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        entry_signal = self._advance(bar, trade=True)
        instrument_id = self.config.instrument_id
        is_short = self.portfolio.is_net_short(instrument_id)
        is_long = self.portfolio.is_net_long(instrument_id)
        if not self._exit_pending and (is_short or is_long):
            average = self._average_fill()
            if average is None or self._stop_hit(
                average, short=is_short, high=bar.high.as_double(), low=bar.low.as_double(),
            ):
                self._exit_pending = True
        if self._exit_pending:
            self._run_exit_latch(is_short or is_long)
            return
        if not entry_signal or self._has_pending() or is_short or is_long:
            return
        price = bar.close.as_double()
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )

    def _stop_hit(self, average: float, *, short: bool, high: float, low: float) -> bool:
        pct = float(self.config.stop_loss_pct)
        if short:
            return high * 100.0 >= average * (100.0 + pct)
        return low * 100.0 <= average * (100.0 - pct)

    def _average_fill(self) -> float | None:
        for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _run_exit_latch(self, has_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if has_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        instrument_id = self.config.instrument_id
        flat = not (
            self.portfolio.is_net_short(instrument_id) or self.portfolio.is_net_long(instrument_id)
        )
        if self._exit_pending and flat and not self._has_pending():
            self._exit_pending = False

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_price = bar.open.as_double()
        close = bar.close.as_double()
        self._ema.update_raw(close)
        self._opens.append(open_price)
        self._closes.append(close)
        self._ema_values.append(float(self._ema.value))
        if not trade or not self._ema.initialized:
            return False
        return _source_entry_signal(
            list(self._opens),
            list(self._closes),
            list(self._ema_values),
            int(self.config.pullback_candles),
            int(self.config.engulfing_candles),
        )

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._opens.clear()
        self._closes.clear()
        self._ema_values.clear()
        self._exit_pending = False
