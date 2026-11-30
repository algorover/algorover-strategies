from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from math import log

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

STRATEGY_SLUG = "ichimoku-kumo-twist-gold-absorbing-strategy"


class _DonchianMidpoint:
    """Track the midpoint of the rolling highest high and lowest low."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)

    def update(self, high: float, low: float) -> float:
        self._highs.append(high)
        self._lows.append(low)
        return (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()


class _KumoTwistSignal:
    """Return 1/-1 when the current cloud spans cross up/down, otherwise 0."""

    def __init__(
        self,
        conversion_period: int,
        base_period: int,
        lagging_span2_period: int,
        drop_first_n_candles: int,
        use_log_scaling: bool,
    ) -> None:
        if drop_first_n_candles < 0:
            raise ValueError("drop_first_n_candles must be non-negative")
        self._conversion = _DonchianMidpoint(conversion_period)
        self._base = _DonchianMidpoint(base_period)
        self._span2 = _DonchianMidpoint(lagging_span2_period)
        self._drop_first_n_candles = drop_first_n_candles
        self._use_log_scaling = use_log_scaling
        self._bars_seen = 0
        self._previous_difference: float | None = None

    def update(self, high: float, low: float) -> int:
        self._bars_seen += 1
        if self._bars_seen <= self._drop_first_n_candles:
            return 0
        if self._use_log_scaling:
            if high <= 0.0 or low <= 0.0:
                raise ValueError("log-scaled prices must be positive")
            high = log(high)
            low = log(low)

        conversion = self._conversion.update(high, low)
        base = self._base.update(high, low)
        lead_line1 = (conversion + base) / 2.0
        lead_line2 = self._span2.update(high, low)
        difference = lead_line1 - lead_line2
        previous = self._previous_difference
        self._previous_difference = difference
        if previous is None:
            return 0
        if difference > 0.0 and previous <= 0.0:
            return 1
        if difference < 0.0 and previous >= 0.0:
            return -1
        return 0

    def reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._span2.reset()
        self._bars_seen = 0
        self._previous_difference = None


class IchimokuKumoTwistGoldAbsorbingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 20
    base_period: PositiveInt = 60
    lagging_span2_period: PositiveInt = 120
    drop_first_n_candles: int = 1
    use_log_scaling: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00075
    from_year: int = 2017
    from_month: int = 10
    from_day: int = 3
    to_year: int = 9999
    to_month: int = 1
    to_day: int = 1
    warmup_days: PositiveInt = 1


class IchimokuKumoTwistGoldAbsorbingStrategy(Strategy):
    """Trade reversals when the undisplaced Ichimoku cloud spans cross.

    The executable FMZ Pine source crosses lead line 1 and lead line 2. Its
    plotted displacement does not affect entries. The source exposes a stop-loss
    switch but never submits a stop or exit order. Opposite signals close the
    current position and enter the other side, matching Pine ``strategy.entry``
    reversal behavior.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1 HYPE maps to order_fraction 0.00061133). A reversal closes
    reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuKumoTwistGoldAbsorbingStrategyConfig) -> None:
        super().__init__(config)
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
        if config.drop_first_n_candles < 0:
            raise ValueError("drop_first_n_candles must be non-negative")
        self._window_start_ns = self._utc_ns(
            config.from_year,
            config.from_month,
            config.from_day,
            0,
            0,
        )
        self._window_end_ns = self._utc_ns(
            config.to_year,
            config.to_month,
            config.to_day,
            23,
            59,
        )
        if self._window_start_ns >= self._window_end_ns:
            raise ValueError("trading window start must precede end")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signal = _KumoTwistSignal(
            conversion_period=int(config.conversion_period),
            base_period=int(config.base_period),
            lagging_span2_period=int(config.lagging_span2_period),
            drop_first_n_candles=config.drop_first_n_candles,
            use_log_scaling=config.use_log_scaling,
        )

    @staticmethod
    def _utc_ns(year: int, month: int, day: int, hour: int, minute: int) -> int:
        value = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        return int((value - epoch).total_seconds() * 1_000_000_000)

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
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._update_signal(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if (
            signal == 0
            or not self._in_trading_window(bar.ts_event)
            or self._has_pending_orders()
        ):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()
        if signal > 0 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signal < 0 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _update_signal(self, bar: Bar) -> int:
        return self._signal.update(bar.high.as_double(), bar.low.as_double())

    def _in_trading_window(self, timestamp_ns: int) -> bool:
        return self._window_start_ns < timestamp_ns < self._window_end_ns

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signal.reset()
        self._pending_reversal = None
        self._exit_pending = False
