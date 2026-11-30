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
from nautilus_trader.config import NonNegativeInt, PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-eight-signal-threshold-flip"


class _CrossRecency:
    """Track bars since last crossover vs crossunder (Pine barssince)."""

    def __init__(self) -> None:
        self._bars_since_over: int | None = None
        self._bars_since_under: int | None = None
        self._prev_left: float | None = None
        self._prev_right: float | None = None

    def update(self, left: float, right: float) -> None:
        if self._prev_left is not None and self._prev_right is not None:
            if self._prev_left <= self._prev_right and left > right:
                self._bars_since_over = 0
            elif self._prev_left >= self._prev_right and left < right:
                self._bars_since_under = 0
            else:
                if self._bars_since_over is not None:
                    self._bars_since_over += 1
                if self._bars_since_under is not None:
                    self._bars_since_under += 1
        self._prev_left = left
        self._prev_right = right

    def over_more_recent(self) -> bool:
        if self._bars_since_over is None:
            return False
        if self._bars_since_under is None:
            return True
        return self._bars_since_over < self._bars_since_under

    def reset(self) -> None:
        self._bars_since_over = None
        self._bars_since_under = None
        self._prev_left = None
        self._prev_right = None


def _kumo_cross_more_recent(upper: _CrossRecency, lower: _CrossRecency) -> bool:
    over = upper._bars_since_over  # noqa: SLF001
    under = lower._bars_since_under  # noqa: SLF001
    if over is None:
        return False
    if under is None:
        return True
    return over < under


class IchimokuEightSignalThresholdFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    displacement: PositiveInt = 26
    bullish_threshold: PositiveInt = 8
    bearish_threshold: NonNegativeInt = 0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 120


class IchimokuEightSignalThresholdFlip(Strategy):
    """Ichimoku eight-signal consensus count with threshold flip.

    FMZ index 4178 — 多重信号一致性云层边缘突破策略-Multi-Signal-Convergence-Cloud-Edge-Breakout-Strategy.md.
    Pine CloudEdge: count eight bullish Ichimoku conditions; enter long when count
    >= ``bullish_threshold`` (default 8) and short when count <= ``bearish_threshold``
    (default 0). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuEightSignalThresholdFlipConfig) -> None:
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
        disp = int(config.displacement)
        cap = int(config.senkou_b_period) + disp + 10
        self._highs: deque[float] = deque(maxlen=cap)
        self._lows: deque[float] = deque(maxlen=cap)
        self._closes: deque[float] = deque(maxlen=cap)
        self._senkou_a: deque[float] = deque(maxlen=disp + 2)
        self._senkou_b: deque[float] = deque(maxlen=disp + 2)
        self._cross_chikou_tenkan = _CrossRecency()
        self._cross_chikou_kijun = _CrossRecency()
        self._cross_tenkan_kijun = _CrossRecency()
        self._cross_chikou_kumo_upper = _CrossRecency()
        self._cross_chikou_kumo_lower = _CrossRecency()
        self._cross_senkou_ab = _CrossRecency()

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
        state = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if state["long"]:
            if is_short:
                if self.config.allow_long:
                    self._reverse(OrderSide.BUY, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_long and self.config.allow_long:
                self._enter(OrderSide.BUY, close)
        elif state["short"]:
            if is_long:
                if self.config.allow_short:
                    self._reverse(OrderSide.SELL, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif not is_short and self.config.allow_short:
                self._enter(OrderSide.SELL, close)

    @staticmethod
    def _donchian(highs: list[float], lows: list[float], period: int) -> float:
        return (max(highs[-period:]) + min(lows[-period:])) / 2.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        tenkan_p = int(self.config.tenkan_period)
        kijun_p = int(self.config.kijun_period)
        senkou_p = int(self.config.senkou_b_period)
        disp = int(self.config.displacement)

        if len(self._closes) < senkou_p + disp + 2:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        closes = list(self._closes)
        tenkan = self._donchian(highs, lows, tenkan_p)
        kijun = self._donchian(highs, lows, kijun_p)
        senkou_b = self._donchian(highs, lows, senkou_p)
        senkou_a = (tenkan + kijun) / 2.0
        self._senkou_a.append(senkou_a)
        self._senkou_b.append(senkou_b)

        if len(self._senkou_a) < disp + 1 or len(closes) <= disp:
            return None

        chikou = closes[-disp - 1]
        displaced_a = self._senkou_a[-disp - 1]
        displaced_b = self._senkou_b[-disp - 1]
        kumo_upper = max(displaced_a, displaced_b)
        kumo_lower = min(displaced_a, displaced_b)

        self._cross_chikou_tenkan.update(chikou, tenkan)
        self._cross_chikou_kijun.update(chikou, kijun)
        self._cross_tenkan_kijun.update(tenkan, kijun)
        self._cross_chikou_kumo_upper.update(chikou, kumo_upper)
        self._cross_chikou_kumo_lower.update(chikou, kumo_lower)
        self._cross_senkou_ab.update(senkou_a, senkou_b)

        signal1 = close > closes[-disp - 1]
        signal2 = close > tenkan
        signal3 = tenkan > kijun
        signal4 = self._cross_chikou_tenkan.over_more_recent()
        signal5 = self._cross_chikou_kijun.over_more_recent()
        signal6 = self._cross_tenkan_kijun.over_more_recent()
        signal7 = _kumo_cross_more_recent(
            self._cross_chikou_kumo_upper,
            self._cross_chikou_kumo_lower,
        )
        signal8 = self._cross_senkou_ab.over_more_recent()

        bullish_count = sum(
            (
                signal1,
                signal2,
                signal3,
                signal4,
                signal5,
                signal6,
                signal7,
                signal8,
            ),
        )
        long_sig = bullish_count >= int(self.config.bullish_threshold)
        short_sig = bullish_count <= int(self.config.bearish_threshold)
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "count": bullish_count}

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

    def _reverse(self, side: OrderSide, price: float, *, close: bool = True) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        if close:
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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._senkou_a.clear()
        self._senkou_b.clear()
        self._cross_chikou_tenkan.reset()
        self._cross_chikou_kijun.reset()
        self._cross_tenkan_kijun.reset()
        self._cross_chikou_kumo_upper.reset()
        self._cross_chikou_kumo_lower.reset()
        self._cross_senkou_ab.reset()
        self._pending_reversal = None
        self._exit_pending = False
