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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema921-ichimoku-cloud-pct-bracket-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _sma(values: deque[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


class Ema921IchimokuCloudPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 9
    ema_slow_length: PositiveInt = 21
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_span_b_period: PositiveInt = 52
    stop_loss_pct: PositiveFloat = 1.5
    take_profit_pct: PositiveFloat = 3.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 60


class Ema921IchimokuCloudPctBracketFlip(Strategy):
    """EMA 9/21 cross entries with Ichimoku cloud short signal and percent brackets.

    FMZ index 5753 (Advanced-Quantitative-Trend-Following-and-Cloud-Reversal-Composite-
    Trading-Strategy.md). Long on ``crossover(ema9, ema21)``; short on ``crossunder(tenkan,
    kijun)`` with price below both cloud spans. Brackets at 1.5%/3% refreshed from bar close
    like Pine ``strategy.exit``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    Because the brackets are re-anchored to each close, the migration also checks
    ``stop_loss_pct`` against the actual average fill on completed bars. Any stop
    or limit hit cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: Ema921IchimokuCloudPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        cap = max(int(config.senkou_span_b_period), int(config.kijun_period)) + 2
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._closes: deque[float] = deque(maxlen=cap)
        self._span_a_inputs: deque[float] = deque(maxlen=2)
        self._prev_ema_fast: float | None = None
        self._prev_ema_slow: float | None = None
        self._prev_tenkan: float | None = None
        self._prev_kijun: float | None = None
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
        trade_id = self.config.instrument_id
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        bracket_hit = False
        if (is_long or is_short) and self._stop_price > 0.0:
            if is_long:
                bracket_hit = low <= self._stop_price or high >= self._take_profit_price
            else:
                bracket_hit = high >= self._stop_price or low <= self._take_profit_price

        long_entry, short_entry = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or bracket_hit or self._stop_breached(bar):
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return
        if self._has_pending():
            return

        close = bar.close.as_double()
        if long_entry and not is_long:
            self._stage(OrderSide.BUY, close, is_short)
        elif short_entry and not is_short:
            self._stage(OrderSide.SELL, close, is_long)
        elif is_long or is_short:
            self._set_brackets(close, long=is_long)

    def _set_brackets(self, close: float, *, long: bool) -> None:
        sl = float(self.config.stop_loss_pct) / 100.0
        tp = float(self.config.take_profit_pct) / 100.0
        if long:
            self._stop_price = close * (1.0 - sl)
            self._take_profit_price = close * (1.0 + tp)
        else:
            self._stop_price = close * (1.0 + sl)
            self._take_profit_price = close * (1.0 - tp)

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._reverse(side, price)
        else:
            self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._set_brackets(price, long=side == OrderSide.BUY)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._closes.append(close)

        tk = int(self.config.tenkan_period)
        kj = int(self.config.kijun_period)
        sb = int(self.config.senkou_span_b_period)
        closes = list(self._closes)
        tenkan = _sma(deque(closes[-tk:], maxlen=tk)) if len(closes) >= tk else None
        kijun = _sma(deque(closes[-kj:], maxlen=kj)) if len(closes) >= kj else None
        senkou_b = _sma(deque(closes[-sb:], maxlen=sb)) if len(closes) >= sb else None

        senkou_a: float | None = None
        if tenkan is not None and kijun is not None:
            self._span_a_inputs.append(tenkan + kijun)
            if len(self._span_a_inputs) >= 2:
                senkou_a = _sma(self._span_a_inputs)

        fast = float(self._ema_fast.value) if self._ema_fast.initialized else None
        slow = float(self._ema_slow.value) if self._ema_slow.initialized else None

        if (
            fast is None
            or slow is None
            or tenkan is None
            or kijun is None
            or senkou_a is None
            or senkou_b is None
            or self._prev_ema_fast is None
            or self._prev_ema_slow is None
            or self._prev_tenkan is None
            or self._prev_kijun is None
        ):
            if fast is not None:
                self._prev_ema_fast = fast
            if slow is not None:
                self._prev_ema_slow = slow
            if tenkan is not None:
                self._prev_tenkan = tenkan
            if kijun is not None:
                self._prev_kijun = kijun
            return False, False

        buy_cond = _crossed_over(self._prev_ema_fast, self._prev_ema_slow, fast, slow)
        sell_cond = (
            _crossed_under(self._prev_tenkan, self._prev_kijun, tenkan, kijun)
            and close < senkou_a
            and close < senkou_b
        )
        self._prev_ema_fast = fast
        self._prev_ema_slow = slow
        self._prev_tenkan = tenkan
        self._prev_kijun = kijun
        if not trade:
            return False, False
        return buy_cond, sell_cond

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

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

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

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
        self._closes.clear()
        self._span_a_inputs.clear()
        self._prev_ema_fast = None
        self._prev_ema_slow = None
        self._prev_tenkan = None
        self._prev_kijun = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
