"""FMZ Ichimoku Cloud and RSI strategy evaluated on completed daily bars."""

from __future__ import annotations

from datetime import timedelta
from typing import Sequence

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

STRATEGY_SLUG = "ichimoku-cloud-and-rsi-combination-strategy"


SOURCE_START_NS = 1_654_041_600_000_000_000


def _midpoint(
    highs: Sequence[float],
    lows: Sequence[float],
    end_index: int,
    period: int,
) -> float:
    """Return the midpoint of the highest high and lowest low in one window."""
    start_index = end_index - period + 1
    return (
        max(highs[start_index : end_index + 1])
        + min(lows[start_index : end_index + 1])
    ) / 2.0


def wilder_rsi(closes: Sequence[float], period: int) -> float | None:
    """Return PineScript-compatible RSI using Wilder's recursive smoothing."""
    if len(closes) <= period:
        return None

    changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
    seed = changes[:period]
    average_gain = sum(max(change, 0.0) for change in seed) / period
    average_loss = sum(max(-change, 0.0) for change in seed) / period

    for change in changes[period:]:
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        average_gain = ((period - 1) * average_gain + gain) / period
        average_loss = ((period - 1) * average_loss + loss) / period

    if average_gain == 0.0 and average_loss == 0.0:
        return None
    if average_loss == 0.0:
        return 100.0
    if average_gain == 0.0:
        return 0.0
    relative_strength = average_gain / average_loss
    return 100.0 - (100.0 / (1.0 + relative_strength))


def combination_signal(
    *,
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    tenkan_period: int,
    kijun_period: int,
    senkou_b_period: int,
    chikou_offset: int,
    senkou_offset: int,
    rsi_period: int,
) -> str | None:
    """Return the source entry direction, or ``None`` when no state is active.

    PineScript uses ``offset - 1`` for both momentum and the displaced cloud.
    The Tenkan/Kijun comparisons are persistent states rather than fresh crosses.
    """
    cloud_lookback = senkou_offset - 1
    chikou_lookback = chikou_offset - 1
    required = max(
        tenkan_period,
        kijun_period,
        senkou_b_period + cloud_lookback,
        chikou_lookback + 1,
        rsi_period + 1,
    )
    if len(highs) < required or len(lows) < required or len(closes) < required:
        return None

    current_index = len(closes) - 1
    cloud_index = current_index - cloud_lookback
    tenkan = _midpoint(highs, lows, current_index, tenkan_period)
    kijun = _midpoint(highs, lows, current_index, kijun_period)
    cloud_tenkan = _midpoint(highs, lows, cloud_index, tenkan_period)
    cloud_kijun = _midpoint(highs, lows, cloud_index, kijun_period)
    senkou_a = (cloud_tenkan + cloud_kijun) / 2.0
    senkou_b = _midpoint(highs, lows, cloud_index, senkou_b_period)
    cloud_high = max(senkou_a, senkou_b)
    cloud_low = min(senkou_a, senkou_b)
    momentum = closes[current_index] - closes[current_index - chikou_lookback]
    rsi = wilder_rsi(closes, rsi_period)
    if rsi is None:
        return None

    bullish = tenkan > kijun and momentum > 0.0 and closes[current_index] > cloud_high
    bearish = tenkan < kijun and momentum < 0.0 and closes[current_index] < cloud_low
    if bullish and rsi < 50.0:
        return "LONG"
    if bearish and rsi > 50.0:
        return "SHORT"
    return None


class IchimokuCloudRsiCombinationStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving all representable FMZ numeric defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    chikou_offset: PositiveInt = 26
    senkou_offset: PositiveInt = 26
    rsi_period: PositiveInt = 14
    long_entry: bool = True
    short_entry: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 77


class IchimokuCloudRsiCombinationStrategy(Strategy):
    """Enter or reverse when the source Ichimoku and RSI state is active.

    A disabled direction closes an opposite position without opening a new one.
    The FMZ code defines no stop-loss or take-profit order.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A queued
    reversal opens from ``on_position_closed`` only once flat with no working
    orders. The V3-added ``stop_loss_pct`` is checked from the actual average
    fill on completed daily bars; a breach drops any queued reversal, cancels
    orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudRsiCombinationStrategyConfig) -> None:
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
        self._bars: list[Bar] = []
        self._closes: list[float] = []
        self._pending_side: OrderSide | None = None
        self._last_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.config.bar_type:
            return
        self._append_bar(bar)
        self._last_price = bar.close.as_double()
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if bar.ts_event < SOURCE_START_NS or self._has_active_orders():
            return

        signal = combination_signal(
            highs=[item.high.as_double() for item in self._bars],
            lows=[item.low.as_double() for item in self._bars],
            closes=self._closes,
            tenkan_period=self.config.tenkan_period,
            kijun_period=self.config.kijun_period,
            senkou_b_period=self.config.senkou_b_period,
            chikou_offset=self.config.chikou_offset,
            senkou_offset=self.config.senkou_offset,
            rsi_period=self.config.rsi_period,
        )
        if signal == "LONG":
            self._handle_signal(OrderSide.BUY, self.config.long_entry)
        elif signal == "SHORT":
            self._handle_signal(OrderSide.SELL, self.config.short_entry)

    def _append_bar(self, bar: Bar) -> None:
        """Append one bar to aligned price and recursive RSI history."""
        self._bars.append(bar)
        self._closes.append(bar.close.as_double())

    def _has_active_orders(self) -> bool:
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

    def _handle_signal(self, side: OrderSide, entry_enabled: bool) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        opposite_open = is_short if side == OrderSide.BUY else is_long
        same_side_open = is_long if side == OrderSide.BUY else is_short

        if opposite_open:
            self._pending_side = side if entry_enabled else None
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif entry_enabled and not same_side_open and self._last_price is not None:
            self._enter(side, self._last_price)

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
        self._pending_side = None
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
        """Submit a queued reversal only once flat with no working orders."""
        self._release_exit_latch_if_flat()
        if self._pending_side is None or self._last_price is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        side = self._pending_side
        self._pending_side = None
        self._enter(side, self._last_price)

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
        self._pending_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._closes.clear()
        self._pending_side = None
        self._last_price = None
        self._exit_pending = False
