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

STRATEGY_SLUG = "ema-macd-rsi-dynamic-exit-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _wilder_rsi(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    gains = 0.0
    losses = 0.0
    seq = list(closes)[-length - 1 :]
    for i in range(1, len(seq)):
        delta = seq[i] - seq[i - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    if losses == 0.0:
        return 100.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


class EmaMacdRsiDynamicExitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short_length: PositiveInt = 50
    ema_long_length: PositiveInt = 200
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    stop_loss_pct: PositiveFloat = 1.5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36
    warmup_days: PositiveInt = 30


class EmaMacdRsiDynamicExitLong(Strategy):
    """EMA stack MACD entry with dynamic danger exit and fixed stop.

    FMZ index 5262 (Adaptive-Trend-Following-Strategy-with-Dynamic-Take-Profit-Using-
    Multiple-Technical-Indicators.md). Long-only: buy on bullish EMA stack, MACD cross
    up, RSI below overbought; exit on danger composite or 1.5% stop from entry avg.
    Title mentions 15m but executable backtest ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Hand-rolled Wilder RSI on 0–100 scale.

    Managed runtime contract: one long position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replacing
    the legacy ``notional_fraction``). The existing close-based stop is kept; a
    stop hit cancels orders and latches reduce-only closes until actually flat.
    A position without a recorded stop (restart) rebuilds it from the actual
    average fill, or is closed through the latch when no fill price exists.
    """

    def __init__(self, config: EmaMacdRsiDynamicExitLongConfig) -> None:
        super().__init__(config)
        if config.ema_short_length >= config.ema_long_length:
            raise ValueError("ema_short_length must be less than ema_long_length")
        if config.macd_fast_length >= config.macd_slow_length:
            raise ValueError("macd_fast_length must be less than macd_slow_length")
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
        self._ema_short = ExponentialMovingAverage(int(config.ema_short_length))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._closes: deque[float] = deque(maxlen=int(config.rsi_length) + 5)
        self._rsi_history: deque[float] = deque(maxlen=3)
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._macd_ready = False
        self._stop_price = 0.0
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
        state = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        unprotected = is_long and not self._rebuild_stop_if_missing()
        stop_hit = is_long and self._stop_price > 0.0 and close <= self._stop_price
        if self._exit_pending or unprotected or stop_hit or is_short:
            self._stop_price = 0.0
            self._run_exit_latch(is_long, is_short)
            return
        if state is None or self._has_pending():
            return
        if state["buy"] and not is_long:
            self._open(OrderSide.BUY, close)
        elif is_long and state["danger"]:
            self.close_all_positions(trade_id, reduce_only=True)
            self._stop_price = 0.0

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._stop_price = price * (1.0 - float(self.config.stop_loss_pct) / 100.0)

    def _rebuild_stop_if_missing(self) -> bool:
        """Rebuild a missing stop (e.g. after restart) from the actual average fill."""
        if self._stop_price > 0.0:
            return True
        average = max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)
        if average <= 0.0:
            return False
        self._stop_price = average * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if not (
            self._ema_short.initialized
            and self._ema_long.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
        ):
            return None
        macd_line = self._macd_fast.value - self._macd_slow.value
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        rsi = _wilder_rsi(self._closes, int(self.config.rsi_length))
        if rsi is None:
            return None
        self._rsi_history.append(rsi)

        prev_macd = self._prev_macd if self._macd_ready else macd_line
        prev_signal = self._prev_signal if self._macd_ready else self._macd_signal.value
        bullish = self._ema_short.value > self._ema_long.value
        bearish = self._ema_short.value < self._ema_long.value
        buy = bullish and _crossed_over(
            prev_macd,
            prev_signal,
            macd_line,
            self._macd_signal.value,
        ) and rsi < float(self.config.rsi_overbought)
        rsi_falling = len(self._rsi_history) >= 3 and (
            self._rsi_history[-1] < self._rsi_history[-2] < self._rsi_history[-3]
        )
        danger = bearish or close < self._ema_short.value or _crossed_under(
            prev_macd,
            prev_signal,
            macd_line,
            self._macd_signal.value,
        ) or (rsi > float(self.config.rsi_overbought) and rsi_falling)

        self._prev_macd = macd_line
        self._prev_signal = self._macd_signal.value
        self._macd_ready = True
        if trade and buy:
            entry = close
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
            if positions:
                entry = float(positions[0].avg_px_open)
            self._stop_price = entry * (1.0 - float(self.config.stop_loss_pct) / 100.0)
        if not trade:
            return None
        return {"buy": buy, "danger": danger}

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

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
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

    # --------------------------------------------------------------- openings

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
        self._ema_short.reset()
        self._ema_long.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._closes.clear()
        self._rsi_history.clear()
        self._prev_macd = 0.0
        self._prev_signal = 0.0
        self._macd_ready = False
        self._stop_price = 0.0
        self._exit_pending = False
