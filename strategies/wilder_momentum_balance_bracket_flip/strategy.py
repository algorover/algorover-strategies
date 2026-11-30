from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.enums import OrderSide, OrderType
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "wilder-momentum-balance-bracket-flip"


def _pine_momentum(closes: deque[float], lag: int, period: int) -> float | None:
    if len(closes) <= lag + period:
        return None
    values = list(closes)
    idx = len(values) - 1 - lag
    return values[idx] - values[idx - period]


def _balance_bracket(
    high: float,
    low: float,
    close: float,
    *,
    is_long: bool,
) -> tuple[float, float]:
    midpoint = (high + low + close) / 3.0
    bar_range = high - low
    if is_long:
        stop = midpoint - bar_range
        target = 2.0 * midpoint - low
        return target, stop
    stop = midpoint + bar_range
    target = 2.0 * midpoint - high
    return target, stop


def _exits_straddle(price: float, target: float, stop: float, *, is_long: bool) -> bool:
    """True when ``price`` lies strictly between the stop and the target on their proper sides."""
    if is_long:
        return stop < price < target
    return target < price < stop


class WilderMomentumBalanceBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    momentum_period: PositiveInt = 2
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.39
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class WilderMomentumBalanceBracketFlip(Strategy):
    """Wilder Trend Balance Point momentum entries with prior-bar bracket exits.

    FMZ index 4357 (威尔德趋势均衡点系统Welles-Wilders-Trend-Balance-Point-System.md).
    Long when ``mom(close, N)[1]`` exceeds ``mom[2]`` and ``mom[3]``; short when
    ``mom[1]`` is below both. Bracket stop/target use prior bar typical price ± range.
    Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: the market entry of every bracket goes through the shared
    capital-fraction decision with the Runtime exposure snapshot (``_qty``). The venue
    stop-market and take-profit legs are reduce-only (OUO) and remain the loss exit.
    While a position is open its resting legs keep the strategy from acting (as in the
    source); an open position without a resting reduce-only stop (restart, rejected or
    cancelled leg) cannot rebuild the prior-bar stop from ``avg_px_open``, so it is
    closed through a latch (cancel open orders, reduce-only close until flat with nothing
    pending). A signal whose prior-bar stop or target is already crossed by the current
    close is skipped: its stop would trigger, or its post-only target be rejected, at once.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, unprotected-position exit
    latch.
    """

    def __init__(self, config: WilderMomentumBalanceBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        history = int(config.momentum_period) + 8
        self._closes: deque[float] = deque(maxlen=history)
        self._bars: deque[tuple[float, float, float]] = deque(maxlen=3)
        self._exit_pending = False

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
        signals = self._advance(bar, trade=True)
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        in_position = is_long or self.portfolio.is_net_short(iid)
        if in_position and not self._exit_pending and not self._has_protective_stop(is_long=is_long):
            # No resting reduce-only stop protects the position: exit instead of holding it.
            self._exit_pending = True
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or in_position or self._has_pending():
            # An open position is managed by its resting bracket legs.
            return
        long_sig, short_sig, ref_bar = signals
        if ref_bar is None:
            return
        close = bar.close.as_double()
        if long_sig:
            self._submit_bracket(OrderSide.BUY, ref_bar, close)
        elif short_sig:
            self._submit_bracket(OrderSide.SELL, ref_bar, close)

    def _has_protective_stop(self, *, is_long: bool) -> bool:
        exit_side = OrderSide.SELL if is_long else OrderSide.BUY
        iid = self.config.instrument_id
        orders = list(self.cache.orders_open(instrument_id=iid, strategy_id=self.id))
        orders += list(self.cache.orders_inflight(instrument_id=iid, strategy_id=self.id))
        return any(
            order.is_reduce_only
            and order.order_type == OrderType.STOP_MARKET
            and order.side == exit_side
            for order in orders
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, tuple[float, float, float] | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        period = int(self.config.momentum_period)
        mom1 = _pine_momentum(self._closes, 1, period)
        mom2 = _pine_momentum(self._closes, 2, period)
        mom3 = _pine_momentum(self._closes, 3, period)
        if mom1 is None or mom2 is None or mom3 is None:
            return None
        self._bars.append((high, low, close))
        if len(self._bars) < 2:
            return None
        ref_bar = self._bars[-2]
        long_sig = mom1 > mom2 and mom1 > mom3
        short_sig = mom1 < mom2 and mom1 < mom3
        if not trade:
            return long_sig, short_sig, ref_bar
        return long_sig, short_sig, ref_bar

    def _submit_bracket(self, side: OrderSide, ref_bar: tuple[float, float, float], price: float) -> None:
        assert self.instrument is not None
        ref_high, ref_low, ref_close = ref_bar
        is_long = side == OrderSide.BUY
        target, stop = _balance_bracket(ref_high, ref_low, ref_close, is_long=is_long)
        try:
            tp_price = self.instrument.make_price(target)
            sl_price = self.instrument.make_price(stop)
        except ValueError:
            return
        if not _exits_straddle(price, tp_price.as_double(), sl_price.as_double(), is_long=is_long):
            return
        quantity = self._qty(ref_close)
        if quantity is None:
            return
        # The factory marks the take-profit and stop-loss legs reduce-only.
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            sl_trigger_price=sl_price,
            tp_price=tp_price,
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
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
        self._exit_pending = False
        self._closes.clear()
        self._bars.clear()
