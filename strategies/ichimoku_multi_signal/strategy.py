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

STRATEGY_SLUG = "ichimoku-multi-signal"


class _DonchianMid:
    """Track the midpoint of the rolling highest high and lowest low."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0


class _IchimokuPriceCloudSignal:
    """Reproduce Pine's displaced Price X Kumo level signals."""

    def __init__(
        self,
        conversion_periods: int,
        base_periods: int,
        span_b_periods: int,
        displacement: int,
    ) -> None:
        self._conversion = _DonchianMid(conversion_periods)
        self._base = _DonchianMid(base_periods)
        self._span_b = _DonchianMid(span_b_periods)
        self._span_a_history: deque[float | None] = deque(maxlen=displacement)
        self._span_b_history: deque[float | None] = deque(maxlen=displacement)

    def update(self, high: float, low: float, close: float) -> tuple[bool, bool] | None:
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._span_b.update(high, low)

        conversion = self._conversion.value
        base = self._base.value
        span_a = None if conversion is None or base is None else (conversion + base) / 2.0
        self._span_a_history.append(span_a)
        self._span_b_history.append(self._span_b.value)
        if len(self._span_a_history) < self._span_a_history.maxlen:
            return None

        displaced_a = self._span_a_history[0]
        displaced_b = self._span_b_history[0]
        if displaced_a is None or displaced_b is None:
            return None
        cloud_high = max(displaced_a, displaced_b)
        cloud_low = min(displaced_a, displaced_b)
        return close > cloud_high, close < cloud_low


class IchimokuMultiSignalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    span_b_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    take_profit_enabled: bool = False
    take_profit_percent: PositiveFloat = 50.0
    take_profit_ticks: PositiveInt = 1000
    stop_loss_enabled: bool = False
    stop_loss_ticks: PositiveInt = 1000
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77
    warmup_days: PositiveInt = 4


class IchimokuMultiSignal(Strategy):
    """Trade both directions from price relative to the displaced Ichimoku cloud.

    This ports the representable FMZ 431892 defaults: Price X Kumo on one-hour
    bars, no entry or exit filters, both long and short entries, and disabled
    take-profit and stop-loss orders (the ``take_profit_*``/``stop_loss_enabled``/
    ``stop_loss_ticks`` inputs are retained for parity but have no effect). An
    opposite signal closes the net position; the new side opens on a later bar
    only if the signal still holds while flat.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1-unit order maps to ``order_fraction``). The added ``stop_loss_pct`` is
    checked from the actual average fill on completed bars; a breach cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuMultiSignalConfig) -> None:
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
        self.signal_bar_type = config.bar_type
        self._signal = _IchimokuPriceCloudSignal(
            conversion_periods=int(config.conversion_periods),
            base_periods=int(config.base_periods),
            span_b_periods=int(config.span_b_periods),
            displacement=int(config.displacement),
        )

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if signals is None or self._has_pending():
            return
        buy_signal, sell_signal = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if buy_signal:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif sell_signal:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short:
                self._enter(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        return self._signal.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )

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
        self._signal = _IchimokuPriceCloudSignal(
            conversion_periods=int(self.config.conversion_periods),
            base_periods=int(self.config.base_periods),
            span_b_periods=int(self.config.span_b_periods),
            displacement=int(self.config.displacement),
        )
        self._exit_pending = False
