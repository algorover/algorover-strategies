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

STRATEGY_SLUG = "ichimoku-cloud-break-percent-bracket"


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class IchimokuCloudBreakPercentBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    take_profit_pct: PositiveFloat = 5.0
    stop_loss_pct: PositiveFloat = 0.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class IchimokuCloudBreakPercentBracket(Strategy):
    """Delayed Ichimoku cloud breakout with percent brackets.

    FMZ index 2975 — Ichimoku-Balance-Line-Trend-Tracking-Strategy.md.
    Pine enters flat-only on ``crossover(close, max(spanA[d], spanB[d]))`` /
    ``crossunder(close, min(spanA[d], spanB[d]))`` with displacement 26, then
    ``strategy.exit`` at 5% profit / 0.5% loss. Source 5-minute backtest mapped
    to 1-hour bars for catalog coverage.

    Changelog:
    - 2026-08-12: Match Pine short TP ``avg/(1+goal%)`` (not ``avg*(1-goal%)``);
      evaluate flat-only entries before bracket exits so same-bar re-entry cannot occur.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. Bracket
    hits cancel orders and latch reduce-only closes until actually flat; after
    a restart that lost bracket state they are rebuilt from the actual average fill.
    """

    def __init__(self, config: IchimokuCloudBreakPercentBracketConfig) -> None:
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
        self._conversion = _DonchianMid(int(config.conversion_period))
        self._base = _DonchianMid(int(config.base_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        lag = int(config.displacement) + 1
        self._span_a_hist: deque[float] = deque(maxlen=lag)
        self._span_b_hist: deque[float] = deque(maxlen=lag)
        self._prev_close: float | None = None
        self._prev_cloud_top: float | None = None
        self._prev_cloud_bottom: float | None = None
        self._tp_price = 0.0
        self._sl_price = 0.0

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
        cloud = self._advance(bar)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and (self._tp_price <= 0.0 or self._sl_price <= 0.0):
            self._rebuild_brackets_from_fill()
        bracket_hit = (is_long and self._brackets_hit_long(close)) or (
            is_short and self._brackets_hit_short(close)
        )
        if self._exit_pending or bracket_hit:
            self._clear_brackets()
            self._run_exit_latch()
            return
        if cloud is None or self._has_pending():
            return
        close, cloud_top, cloud_bottom, cross_up, cross_down = cloud
        # Pine checks ``position_size == 0`` before exits; entries only from flat.
        if not is_long and not is_short:
            if cross_up and self.config.allow_long:
                if self._enter(OrderSide.BUY, close):
                    self._set_brackets_long(close)
            elif cross_down and self.config.allow_short:
                if self._enter(OrderSide.SELL, close):
                    self._set_brackets_short(close)

    def _rebuild_brackets_from_fill(self) -> None:
        """Restore brackets from the actual average fill after a restart lost them."""
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long:
                self._set_brackets_long(average)
            elif position.is_short:
                self._set_brackets_short(average)
            return

    def _advance(
        self,
        bar: Bar,
    ) -> tuple[float, float, float, bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_top = self._prev_cloud_top
        prev_bottom = self._prev_cloud_bottom
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._senkou_b.update(high, low)
        if (
            not self._conversion.initialized
            or not self._base.initialized
            or not self._senkou_b.initialized
        ):
            self._prev_close = close
            return None
        tenkan = self._conversion.value
        kijun = self._base.value
        senkou_b = self._senkou_b.value
        assert tenkan is not None and kijun is not None and senkou_b is not None
        span_a = (tenkan + kijun) / 2.0
        span_b = senkou_b
        self._span_a_hist.append(span_a)
        self._span_b_hist.append(span_b)
        if len(self._span_a_hist) < self._span_a_hist.maxlen:
            self._prev_close = close
            return None
        cloud_top = max(self._span_a_hist[0], self._span_b_hist[0])
        cloud_bottom = min(self._span_a_hist[0], self._span_b_hist[0])
        cross_up = False
        cross_down = False
        if prev_close is not None and prev_top is not None and prev_bottom is not None:
            cross_up = prev_close <= prev_top and close > cloud_top
            cross_down = prev_close >= prev_bottom and close < cloud_bottom
        self._prev_close = close
        self._prev_cloud_top = cloud_top
        self._prev_cloud_bottom = cloud_bottom
        return close, cloud_top, cloud_bottom, cross_up, cross_down

    def _set_brackets_long(self, entry: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._sl_price = entry * (1.0 - sl)
        self._tp_price = entry * (1.0 + tp)

    def _set_brackets_short(self, entry: float) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        self._sl_price = entry * (1.0 + sl)
        # Pine: shortGoal = avg - avg/(1+goal%) → exit at avg/(1+goal%).
        self._tp_price = entry / (1.0 + tp)

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def _brackets_hit_long(self, close: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return close >= self._tp_price or close <= self._sl_price

    def _brackets_hit_short(self, close: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return close <= self._tp_price or close >= self._sl_price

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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._conversion.reset()
        self._base.reset()
        self._senkou_b.reset()
        self._span_a_hist.clear()
        self._span_b_hist.clear()
        self._prev_close = None
        self._prev_cloud_top = None
        self._prev_cloud_bottom = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
