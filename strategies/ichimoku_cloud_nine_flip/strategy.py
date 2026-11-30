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

STRATEGY_SLUG = "ichimoku-cloud-nine-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _crossed(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return (prev_a <= prev_b and a > b) or (prev_a >= prev_b and a < b)


class _IchimokuCloudNineState:
    def __init__(
        self,
        conversion_period: int,
        base_period: int,
        span_b_period: int,
        displacement: int,
    ) -> None:
        self._conversion_period = conversion_period
        self._base_period = base_period
        self._span_b_period = span_b_period
        self._displacement = displacement
        cap = span_b_period + displacement + 5
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=cap)
        self._span_a: deque[float] = deque(maxlen=displacement + 2)
        self._span_b: deque[float] = deque(maxlen=displacement + 2)
        self._cloud_highs: deque[float] = deque(maxlen=displacement + 2)
        self._cloud_lows: deque[float] = deque(maxlen=displacement + 2)

    @staticmethod
    def _donchian(highs: list[float], lows: list[float], period: int) -> float:
        return (max(highs[-period:]) + min(lows[-period:])) / 2.0

    def update(self, high: float, low: float, close: float) -> dict[str, float] | None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        highs = list(self._highs)
        lows = list(self._lows)
        need = self._span_b_period + self._displacement
        if len(highs) < need:
            return None
        tenkan = self._donchian(highs, lows, self._conversion_period)
        kijun = self._donchian(highs, lows, self._base_period)
        span_a_now = (tenkan + kijun) / 2.0
        span_b_now = self._donchian(highs, lows, self._span_b_period)
        self._span_a.append(span_a_now)
        self._span_b.append(span_b_now)
        if len(self._span_a) <= self._displacement:
            return None
        displaced_a = self._span_a[-(self._displacement + 1)]
        displaced_b = self._span_b[-(self._displacement + 1)]
        cloud_high = max(displaced_a, displaced_b)
        cloud_low = min(displaced_a, displaced_b)
        self._cloud_highs.append(cloud_high)
        self._cloud_lows.append(cloud_low)
        mid = (cloud_high + cloud_low) / 2.0
        thickness = ((cloud_high - cloud_low) / mid * 100.0) if mid != 0.0 else 0.0
        lag_close = self._closes[-(self._displacement + 1)] if len(self._closes) > self._displacement else close
        if len(self._cloud_highs) > self._displacement:
            lag_cloud_high = self._cloud_highs[-(self._displacement + 1)]
            lag_cloud_low = self._cloud_lows[-(self._displacement + 1)]
        else:
            lag_cloud_high = float("inf")
            lag_cloud_low = float("-inf")
        return {
            "tenkan": tenkan,
            "kijun": kijun,
            "span_a": span_a_now,
            "span_b": span_b_now,
            "cloud_high": cloud_high,
            "cloud_low": cloud_low,
            "cloud_thickness": thickness,
            "lag_close": lag_close,
            "lag_cloud_high": lag_cloud_high,
            "lag_cloud_low": lag_cloud_low,
        }

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._span_a.clear()
        self._span_b.clear()
        self._cloud_highs.clear()
        self._cloud_lows.clear()


class IchimokuCloudNineFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_period: PositiveInt = 20
    base_period: PositiveInt = 60
    span_b_period: PositiveInt = 120
    displacement: PositiveInt = 30
    wait_for_twist: bool = True
    ignore_lagging_span: bool = True
    bounce_entry: bool = True
    e2e_entry: bool = True
    e2e_require_tk_confluence: bool = True
    min_cloud_thickness_pct: PositiveFloat = 10.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 180


class IchimokuCloudNineFlip(Strategy):
    """Ichimoku Cloud Nine multi-signal entries with cloud and TK exits.

    FMZ index 5667 (面向交易的-Ichimoku-云九策略Trading-oriented-Ichimoku-Cloud-Nine-Strategy.md).
    Implements kumo breakout/twist, TK cross, Kijun bounce, and edge-to-edge entries
    with cloud/TK closes. William fractals default off in Pine. NETTING collapses
    separate Pine entry ids; short e2e uses ``strategy.short`` (Pine typo used long).
    Lagging-span filter uses ``cloud_high[displacement]`` / ``cloud_low[displacement]``.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuCloudNineFlipConfig) -> None:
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
        self._ichi = _IchimokuCloudNineState(
            int(config.conversion_period),
            int(config.base_period),
            int(config.span_b_period),
            int(config.displacement),
        )
        self._prev: dict[str, float] | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._advance(bar=bar, trade=False)
            self._run_exit_latch()
            return
        self._advance(bar=bar, trade=True)

    def _lagging_above(self, close: float, lag_cloud_high: float, lag_close: float) -> bool:
        if self.config.ignore_lagging_span:
            return True
        return close > lag_close and close > lag_cloud_high

    def _lagging_below(self, close: float, lag_cloud_low: float, lag_close: float) -> bool:
        if self.config.ignore_lagging_span:
            return True
        return close < lag_close and close < lag_cloud_low

    def _advance(self, *, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_price = bar.open.as_double()
        cur = self._ichi.update(high, low, close)
        if cur is None:
            return
        prev = self._prev
        self._prev = {**cur, "close": close, "open": open_price, "high": high, "low": low}
        if prev is None or not trade or self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        twist_ok_long = (not self.config.wait_for_twist) or cur["span_a"] > cur["span_b"]
        twist_ok_short = (not self.config.wait_for_twist) or cur["span_a"] < cur["span_b"]

        if is_long and (
            _crossed_under(prev["close"], prev["cloud_high"], close, cur["cloud_high"])
            or _crossed_under(prev["tenkan"], prev["kijun"], cur["tenkan"], cur["kijun"])
            or _crossed(prev["high"], prev["cloud_high"], high, cur["cloud_high"])
            or _crossed_under(prev["close"], prev["cloud_low"], close, cur["cloud_low"])
        ):
            # The reduce-only close is now pending, so no entry on this bar.
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and (
            _crossed_over(prev["close"], prev["cloud_low"], close, cur["cloud_low"])
            or _crossed_over(prev["tenkan"], prev["kijun"], cur["tenkan"], cur["kijun"])
            or _crossed(prev["low"], prev["cloud_low"], low, cur["cloud_low"])
            or _crossed_over(prev["close"], prev["cloud_high"], close, cur["cloud_high"])
        ):
            self.close_all_positions(trade_id, reduce_only=True)
            return

        if self._has_pending():
            return

        lag_above = self._lagging_above(close, cur["lag_cloud_high"], cur["lag_close"])
        lag_below = self._lagging_below(close, cur["lag_cloud_low"], cur["lag_close"])

        enter_long = False
        enter_short = False
        if self.config.allow_long:
            if (
                _crossed_over(prev["close"], prev["cloud_high"], close, cur["cloud_high"])
                and cur["tenkan"] > cur["kijun"]
                and close > cur["kijun"]
                and lag_above
                and twist_ok_long
            ):
                enter_long = True
            elif (
                close > cur["cloud_high"]
                and _crossed_over(prev["tenkan"], prev["kijun"], cur["tenkan"], cur["kijun"])
                and lag_above
                and twist_ok_long
            ):
                enter_long = True
            elif (
                close > cur["cloud_high"]
                and cur["tenkan"] > cur["kijun"]
                and _crossed_over(prev["span_a"], prev["span_b"], cur["span_a"], cur["span_b"])
                and lag_above
            ):
                enter_long = True
            elif self.config.bounce_entry and (
                open_price > cur["cloud_high"]
                and open_price > cur["kijun"]
                and _crossed_under(prev["low"], prev["kijun"], low, cur["kijun"])
                and close > cur["kijun"]
                and cur["tenkan"] > cur["kijun"]
                and cur["kijun"] > cur["cloud_high"]
                and lag_above
            ):
                enter_long = True
            elif self.config.e2e_entry and cur["cloud_thickness"] > float(self.config.min_cloud_thickness_pct):
                if self.config.e2e_require_tk_confluence:
                    if (
                        _crossed_over(prev["close"], prev["cloud_low"], close, cur["cloud_low"])
                        and cur["tenkan"] > cur["kijun"]
                        and open_price > cur["kijun"]
                    ):
                        enter_long = True
                elif (
                    _crossed_over(prev["close"], prev["cloud_low"], close, cur["cloud_low"])
                    and open_price > cur["kijun"]
                ):
                    enter_long = True

        if self.config.allow_short:
            if (
                _crossed_under(prev["close"], prev["cloud_low"], close, cur["cloud_low"])
                and cur["tenkan"] < cur["kijun"]
                and close < cur["kijun"]
                and lag_below
                and twist_ok_short
            ):
                enter_short = True
            elif (
                close < cur["cloud_low"]
                and _crossed_under(prev["tenkan"], prev["kijun"], cur["tenkan"], cur["kijun"])
                and lag_below
                and twist_ok_short
            ):
                enter_short = True
            elif (
                close < cur["cloud_low"]
                and cur["tenkan"] < cur["kijun"]
                and _crossed_under(prev["span_a"], prev["span_b"], cur["span_a"], cur["span_b"])
                and lag_below
            ):
                enter_short = True
            elif self.config.bounce_entry and (
                open_price < cur["cloud_low"]
                and open_price < cur["kijun"]
                and _crossed_over(prev["high"], prev["kijun"], high, cur["kijun"])
                and close < cur["kijun"]
                and cur["tenkan"] < cur["kijun"]
                and cur["kijun"] < cur["cloud_low"]
                and lag_below
            ):
                enter_short = True
            elif self.config.e2e_entry and cur["cloud_thickness"] > float(self.config.min_cloud_thickness_pct):
                if self.config.e2e_require_tk_confluence:
                    if (
                        _crossed_under(prev["close"], prev["cloud_high"], close, cur["cloud_high"])
                        and cur["tenkan"] < cur["kijun"]
                        and open_price < cur["kijun"]
                    ):
                        enter_short = True
                elif (
                    _crossed_under(prev["close"], prev["cloud_high"], close, cur["cloud_high"])
                    and open_price < cur["kijun"]
                ):
                    enter_short = True

        if self._has_pending():
            return
        if enter_long and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif enter_short and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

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
        self._ichi.reset()
        self._prev = None
        self._pending_reversal = None
        self._exit_pending = False
