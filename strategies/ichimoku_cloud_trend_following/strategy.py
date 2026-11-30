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

STRATEGY_SLUG = "ichimoku-cloud-trend-following"


class IchimokuCloudTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_periods: PositiveInt = 9
    kijun_periods: PositiveInt = 26
    senkou_span_b_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13
    warmup_days: PositiveInt = 7


def _evaluate_signals(
    *,
    close: float,
    high: float,
    low: float,
    tenkan: float,
    kijun: float,
    cloud_top: float,
    cloud_bottom: float,
    past_high: float,
    past_low: float,
    crossed_above_cloud: bool,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit signals.

    The FMZ source references the long cloud-breakout expression in both entry
    branches. That asymmetric expression is retained here intentionally.
    """
    above_cloud = close > cloud_top
    below_cloud = close < cloud_bottom
    chikou_above = past_high < close
    chikou_below = past_low > close

    long_pullback = kijun < tenkan and low < kijun and close > kijun
    short_pullback = kijun > tenkan and high > kijun and close < kijun
    long_breakout = crossed_above_cloud and close > tenkan and close > kijun

    enter_long = (long_pullback or long_breakout) and above_cloud and chikou_above
    enter_short = (short_pullback or long_breakout) and below_cloud and chikou_below
    return enter_long, enter_short, close < kijun, close > kijun


class IchimokuCloudTrendFollowing(Strategy):
    """Ichimoku trend follower migrated from FMZ strategy 440698.

    Signals use two-hour bars. Entries combine Kijun pullbacks or the source's
    cloud-breakout expression with displaced-cloud and Chikou filters. Kijun is
    the bar-close trailing exit for both long and short positions.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudTrendFollowingConfig) -> None:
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
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._required_period = max(
            int(config.tenkan_periods),
            int(config.kijun_periods),
            int(config.senkou_span_b_periods),
        )
        raw_length = max(self._required_period, int(config.displacement) + 1)
        self._highs: deque[float] = deque(maxlen=raw_length)
        self._lows: deque[float] = deque(maxlen=raw_length)
        self._span_a: deque[float] = deque(maxlen=int(config.displacement) + 1)
        self._span_b: deque[float] = deque(maxlen=int(config.displacement) + 1)
        self._previous_close: float | None = None
        self._previous_cloud_top: float | None = None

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._advance(bar, trade=False)
            self._run_exit_latch()
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        enter_long, enter_short, exit_long, exit_short = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if enter_long:
            if is_short:
                self._reverse(OrderSide.BUY, bar.close.as_double())
            elif not is_long:
                self._enter(OrderSide.BUY, bar.close.as_double())
        elif enter_short:
            if is_long:
                self._reverse(OrderSide.SELL, bar.close.as_double())
            elif not is_short:
                self._enter(OrderSide.SELL, bar.close.as_double())
        elif (is_long and exit_long) or (is_short and exit_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)

        span_b_periods = int(self.config.senkou_span_b_periods)
        if len(self._highs) < self._required_period:
            self._previous_close = close
            return None

        tenkan = self._midpoint(int(self.config.tenkan_periods))
        kijun = self._midpoint(int(self.config.kijun_periods))
        self._span_a.append((tenkan + kijun) / 2.0)
        self._span_b.append(self._midpoint(span_b_periods))

        displacement = int(self.config.displacement)
        if len(self._span_a) <= displacement or len(self._highs) <= displacement:
            self._previous_close = close
            return None

        displaced_a = self._span_a[0]
        displaced_b = self._span_b[0]
        cloud_top = max(displaced_a, displaced_b)
        cloud_bottom = min(displaced_a, displaced_b)
        crossed_above = (
            self._previous_close is not None
            and self._previous_cloud_top is not None
            and self._previous_close <= self._previous_cloud_top
            and close > cloud_top
        )
        signals = _evaluate_signals(
            close=close,
            high=high,
            low=low,
            tenkan=tenkan,
            kijun=kijun,
            cloud_top=cloud_top,
            cloud_bottom=cloud_bottom,
            past_high=self._highs[-(displacement + 1)],
            past_low=self._lows[-(displacement + 1)],
            crossed_above_cloud=crossed_above,
        )
        self._previous_close = close
        self._previous_cloud_top = cloud_top
        return signals if trade else None

    def _midpoint(self, period: int) -> float:
        highs = list(self._highs)[-period:]
        lows = list(self._lows)[-period:]
        return (max(highs) + min(lows)) / 2.0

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
        quantity = self._quantity(price)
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._span_a.clear()
        self._span_b.clear()
        self._previous_close = None
        self._previous_cloud_top = None
        self._pending_reversal = None
        self._exit_pending = False
