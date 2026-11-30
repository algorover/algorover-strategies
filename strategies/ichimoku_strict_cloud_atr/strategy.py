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

STRATEGY_SLUG = "ichimoku-strict-cloud-atr"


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


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self._rma = _WilderRma(period)
        self._prev_close: float | None = None
        self.value = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        atr_val = self._rma.update(tr)
        if atr_val is None:
            return
        self.value = atr_val
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._rma.reset()
        self._prev_close = None
        self.value = 0.0
        self._initialized = False


class IchimokuStrictCloudAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 20
    conversion_period: PositiveInt = 9
    base_period: PositiveInt = 26
    span_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    min_current_cloud_atr: PositiveFloat = 1.0
    check_base_line_above_cloud: bool = True
    check_conversion_line_above_base_line: bool = True
    check_price_above_conversion_line: bool = True
    check_span_a_point_up: bool = False
    check_span_b_point_up: bool = False
    check_future_span_a_point_up: bool = True
    check_future_span_b_point_up: bool = True
    check_base_line_point_up: bool = True
    check_conversion_line_point_up: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 60


class IchimokuStrictCloudAtr(Strategy):
    """Strict multi-flag Ichimoku cloud gate with span-A stop and base-line exit.

    FMZ index 2974 — Strict-Trend-Following-Strategy-Based-on-Ichimoku-Kinko-Hyo.md
    (BadaBing Ichimoku). Executable Pine ANDs configurable cloud-width (ATR-scaled),
    alignment, and slope flags into ``bing_long/short``; entries fire while flags
    hold (``plotshape`` ``bchange`` markers are display-only). Long/short exits use
    ``strategy.exit`` stop at lagged span A plus ``strategy.close`` on base-line
    cross. ``min_future_cloud_atr`` input is unused in Pine; both clouds share
    ``min_current_cloud_atr * atr``. Bar backtest uses low/high vs span-A stop.

    Changelog:
    - 2026-08-12: Match Pine order — ``strategy.entry`` before ``exit``/``close`` so
      a stop or base-line exit leaves the bar flat (no same-direction re-entry);
      opposite ``bing_*`` may still open after the flat.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    from an open opposite position closes reduce-only first and opens only once
    flat with no working orders; a reversal that cannot open before the next bar
    is dropped. The source span-A stop and base-line exit (recomputed from bar
    history, so also after a restart) and the added fill-based ``stop_loss_pct``
    backstop (from the actual average fill, compared scaled by 100) cancel orders
    and latch reduce-only closes until actually flat; no new entry is submitted
    while that latch is active.
    """

    def __init__(self, config: IchimokuStrictCloudAtrConfig) -> None:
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
        lag = int(config.displacement)
        self._conversion = _DonchianMid(int(config.conversion_period))
        self._base = _DonchianMid(int(config.base_period))
        self._future_span_b = _DonchianMid(int(config.span_b_period))
        self._atr = _WilderAtr(int(config.atr_period))
        self._future_span_a_hist: deque[float] = deque(maxlen=lag + 1)
        self._future_span_b_hist: deque[float] = deque(maxlen=lag + 1)
        self._prev_span_a: float | None = None
        self._prev_span_b: float | None = None
        self._prev_future_span_a: float | None = None
        self._prev_future_span_b: float | None = None
        self._prev_base: float | None = None
        self._prev_conversion: float | None = None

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
        state = self._advance(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        bing_long, bing_short, span_a, base_line = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        # Pine: entry long → exit/close long → entry short → exit/close short.
        if bing_long and self.config.allow_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
                return
            is_long = self._enter(OrderSide.BUY, close)
        if is_long and (low <= span_a or close < base_line):
            self._run_exit_latch()
            is_long = False

        if bing_short and self.config.allow_short and not is_short and not self._exit_pending:
            if is_long:
                self._reverse(OrderSide.SELL, close)
                return
            is_short = self._enter(OrderSide.SELL, close)
        if is_short and (high >= span_a or close > base_line):
            self._run_exit_latch()

    def _advance(self, bar: Bar) -> tuple[bool, bool, float, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._conversion.update(high, low)
        self._base.update(high, low)
        self._future_span_b.update(high, low)
        self._atr.update(high, low, close)
        if (
            not self._conversion.initialized
            or not self._base.initialized
            or not self._future_span_b.initialized
            or not self._atr.initialized
        ):
            return None

        conversion = self._conversion.value
        base_line = self._base.value
        future_span_b = self._future_span_b.value
        assert conversion is not None and base_line is not None and future_span_b is not None
        future_span_a = (conversion + base_line) / 2.0
        self._future_span_a_hist.append(future_span_a)
        self._future_span_b_hist.append(future_span_b)
        if len(self._future_span_a_hist) < self._future_span_a_hist.maxlen:
            self._store_prev(conversion, base_line, future_span_a, future_span_b)
            return None

        span_a = self._future_span_a_hist[0]
        span_b = self._future_span_b_hist[0]
        if self._prev_span_a is None:
            self._store_prev(conversion, base_line, future_span_a, future_span_b, span_a, span_b)
            return None

        min_width = float(self.config.min_current_cloud_atr) * self._atr.value
        current_cloud_long = span_a > span_b + min_width
        current_cloud_short = span_a < span_b - min_width
        future_cloud_long = future_span_a > future_span_b + min_width
        future_cloud_short = future_span_a < future_span_b - min_width

        base_long = (
            base_line > span_a if self.config.check_base_line_above_cloud else True
        )
        base_short = (
            base_line < span_a if self.config.check_base_line_above_cloud else True
        )
        conv_long = (
            conversion > base_line if self.config.check_conversion_line_above_base_line else True
        )
        conv_short = (
            conversion < base_line if self.config.check_conversion_line_above_base_line else True
        )
        price_long = close > conversion if self.config.check_price_above_conversion_line else True
        price_short = close < conversion if self.config.check_price_above_conversion_line else True
        span_a_up_long = (
            span_a > self._prev_span_a if self.config.check_span_a_point_up else True
        )
        span_a_up_short = (
            span_a < self._prev_span_a if self.config.check_span_a_point_up else True
        )
        span_b_up_long = (
            span_b > self._prev_span_b if self.config.check_span_b_point_up else True
        )
        span_b_up_short = (
            span_b < self._prev_span_b if self.config.check_span_b_point_up else True
        )
        fut_a_up_long = (
            future_span_a > self._prev_future_span_a
            if self.config.check_future_span_a_point_up
            else True
        )
        fut_a_up_short = (
            future_span_a < self._prev_future_span_a
            if self.config.check_future_span_a_point_up
            else True
        )
        fut_b_up_long = (
            future_span_b > self._prev_future_span_b
            if self.config.check_future_span_b_point_up
            else True
        )
        fut_b_up_short = (
            future_span_b < self._prev_future_span_b
            if self.config.check_future_span_b_point_up
            else True
        )
        base_slope_long = (
            base_line > self._prev_base if self.config.check_base_line_point_up else True
        )
        base_slope_short = (
            base_line < self._prev_base if self.config.check_base_line_point_up else True
        )
        conv_slope_long = (
            conversion > self._prev_conversion
            if self.config.check_conversion_line_point_up
            else True
        )
        conv_slope_short = (
            conversion < self._prev_conversion
            if self.config.check_conversion_line_point_up
            else True
        )

        bing_long = (
            current_cloud_long
            and future_cloud_long
            and base_long
            and conv_long
            and price_long
            and span_a_up_long
            and span_b_up_long
            and fut_a_up_long
            and fut_b_up_long
            and base_slope_long
            and conv_slope_long
        )
        bing_short = (
            current_cloud_short
            and future_cloud_short
            and base_short
            and conv_short
            and price_short
            and span_a_up_short
            and span_b_up_short
            and fut_a_up_short
            and fut_b_up_short
            and base_slope_short
            and conv_slope_short
        )

        self._store_prev(conversion, base_line, future_span_a, future_span_b, span_a, span_b)
        return bing_long, bing_short, span_a, base_line

    def _store_prev(
        self,
        conversion: float,
        base_line: float,
        future_span_a: float,
        future_span_b: float,
        span_a: float | None = None,
        span_b: float | None = None,
    ) -> None:
        if span_a is not None and span_b is not None:
            self._prev_span_a = span_a
            self._prev_span_b = span_b
        self._prev_future_span_a = future_span_a
        self._prev_future_span_b = future_span_b
        self._prev_base = base_line
        self._prev_conversion = conversion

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
        self._future_span_b.reset()
        self._atr.reset()
        self._future_span_a_hist.clear()
        self._future_span_b_hist.clear()
        self._prev_span_a = self._prev_span_b = None
        self._prev_future_span_a = self._prev_future_span_b = None
        self._prev_base = self._prev_conversion = None
        self._pending_reversal = None
        self._exit_pending = False
