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

STRATEGY_SLUG = "ichimoku-span-bracket-flip"


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 1.0 / period
    return alpha * value + (1.0 - alpha) * prev


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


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


class IchimokuSpanBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    leading_span_period: PositiveInt = 52
    displacement: PositiveInt = 1
    apply_position_filter: bool = True
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 2.0
    atr_mult: PositiveFloat = 0.3
    atr_upper_gate: PositiveFloat = 0.01
    atr_lower_gate: PositiveFloat = 0.06
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class IchimokuSpanBracketFlip(Strategy):
    """Ichimoku Leading Span B cross with percent bracket and position filter.

    FMZ index 3228 (Floor-Crossing-Sawtooth-Profit-Stop-Strategy-Based-on-Moving-Average.md).
    Pine uses donchian(52) as Leading Span B with displacement 1. Long on
    ``crossover(close, span)`` when ATR gate passes; short on reverse cross.
    Position-sequence filter blocks repeating the same direction after a close.
    Bracket stop/take-profit refresh from average entry each bar. Pine ternary
    on flat non-cross bars is ambiguous — entries require crossover plus ATR gate.
    Source backtest ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The source percent
    stop (from the actual average fill, compared scaled by 100) and take-profit
    cancel orders and latch reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuSpanBracketFlipConfig) -> None:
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
        self._lead = _DonchianMid(int(config.leading_span_period))
        self._prev_close: float | None = None
        self._prev_span: float | None = None
        self._prev_close_for_atr: float | None = None
        self._atr_rma: float | None = None
        self._last_closed_side = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        if self._exit_pending:
            self._advance(bar, trade=False)
            self._run_exit_latch()
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        tr = high - low
        if self._prev_close_for_atr is not None:
            tr = max(tr, abs(high - self._prev_close_for_atr), abs(low - self._prev_close_for_atr))
        self._atr_rma = rma_next(self._atr_rma, tr, 14)
        self._prev_close_for_atr = close

        self._lead.update(high, low)
        span = self._lead.value
        prior_close = self._prev_close
        prior_span = self._prev_span

        if span is None or prior_close is None or prior_span is None or self._atr_rma is None:
            self._prev_close = close
            self._prev_span = span
            return

        atr_value = self._atr_rma * float(self.config.atr_mult)
        cross_up = crossed_over(prior_close, prior_span, close, span)
        cross_dn = crossed_over(prior_span, prior_close, span, close)

        if not trade:
            self._prev_close = close
            self._prev_span = span
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        was_long = is_long
        was_short = is_short

        if is_long or is_short:
            entry = self._avg_entry()
            if entry > 0.0:
                pct = float(self.config.stop_loss_pct)
                sl = pct / 100.0
                tp = float(self.config.take_profit_pct) / 100.0
                if is_long:
                    self._stop_price = entry * (1.0 - sl)
                    self._take_profit_price = entry * (1.0 + tp)
                    stop_hit = low * 100.0 <= entry * (100.0 - pct)
                    tp_hit = high >= self._take_profit_price
                else:
                    self._stop_price = entry * (1.0 + sl)
                    self._take_profit_price = entry * (1.0 - tp)
                    stop_hit = high * 100.0 >= entry * (100.0 + pct)
                    tp_hit = low <= self._take_profit_price
                if stop_hit or tp_hit:
                    self._run_exit_latch()
                    is_long = is_short = False

        if was_long and not is_long and not is_short:
            self._last_closed_side = 1
        elif was_short and not is_long and not is_short:
            self._last_closed_side = -1

        if self._has_pending() or self._exit_pending:
            self._prev_close = close
            self._prev_span = span
            return

        long_ok = not self.config.apply_position_filter or self._last_closed_side != 1
        short_ok = not self.config.apply_position_filter or self._last_closed_side != -1
        long_sig = cross_up and atr_value > float(self.config.atr_upper_gate) and long_ok
        short_sig = cross_dn and atr_value < float(self.config.atr_lower_gate) and short_ok

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
            self._last_closed_side = 0
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
            self._last_closed_side = 0

        self._prev_close = close
        self._prev_span = span

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self._lead.reset()
        self._prev_close = None
        self._prev_span = None
        self._prev_close_for_atr = None
        self._atr_rma = None
        self._last_closed_side = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._pending_reversal = None
        self._exit_pending = False
