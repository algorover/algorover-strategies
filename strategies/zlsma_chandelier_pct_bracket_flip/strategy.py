from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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

STRATEGY_SLUG = "zlsma-chandelier-pct-bracket-flip"


def _linear_regression(values: deque[float], offset: int) -> float | None:
    length = len(values)
    if length == 0:
        return None
    x_mean = (length - 1) / 2.0
    y_mean = sum(values) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    if denominator == 0.0:
        return y_mean
    slope = sum(
        (index - x_mean) * (value - y_mean)
        for index, value in enumerate(values)
    ) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


@dataclass(frozen=True)
class _CeSignal:
    buy: bool
    sell: bool


class _ChandelierExit:
    def __init__(self, *, atr_period: int, atr_multiplier: float, use_close: bool) -> None:
        self.atr_period = atr_period
        self.atr_multiplier = atr_multiplier
        self.use_close = use_close
        self._highs: deque[float] = deque(maxlen=atr_period)
        self._lows: deque[float] = deque(maxlen=atr_period)
        self._closes: deque[float] = deque(maxlen=atr_period)
        self._true_ranges: list[float] = []
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._long_stop: float | None = None
        self._short_stop: float | None = None
        self._direction = 1

    def update(self, *, high: float, low: float, close: float) -> _CeSignal:
        true_range = self._true_range(high=high, low=low)
        self._update_atr(true_range)
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)

        buy = sell = False
        if self._atr is not None and len(self._closes) == self.atr_period:
            atr_distance = self.atr_multiplier * self._atr
            highest = max(self._closes) if self.use_close else max(self._highs)
            lowest = min(self._closes) if self.use_close else min(self._lows)
            raw_long_stop = highest - atr_distance
            raw_short_stop = lowest + atr_distance
            previous_long_stop = (
                self._long_stop if self._long_stop is not None else raw_long_stop
            )
            previous_short_stop = (
                self._short_stop if self._short_stop is not None else raw_short_stop
            )
            long_stop = raw_long_stop
            short_stop = raw_short_stop
            if self._previous_close is not None and self._previous_close > previous_long_stop:
                long_stop = max(raw_long_stop, previous_long_stop)
            if self._previous_close is not None and self._previous_close < previous_short_stop:
                short_stop = min(raw_short_stop, previous_short_stop)

            previous_direction = self._direction
            if close > previous_short_stop:
                self._direction = 1
            elif close < previous_long_stop:
                self._direction = -1
            buy = self._direction == 1 and previous_direction == -1
            sell = self._direction == -1 and previous_direction == 1
            self._long_stop = long_stop
            self._short_stop = short_stop

        self._previous_close = close
        return _CeSignal(buy=buy, sell=sell)

    def _true_range(self, *, high: float, low: float) -> float:
        if self._previous_close is None:
            return high - low
        return max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )

    def _update_atr(self, true_range: float) -> None:
        if self._atr is not None:
            self._atr = (self._atr * (self.atr_period - 1) + true_range) / self.atr_period
            return
        self._true_ranges.append(true_range)
        if len(self._true_ranges) == self.atr_period:
            self._atr = sum(self._true_ranges) / self.atr_period

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._true_ranges.clear()
        self._previous_close = None
        self._atr = None
        self._long_stop = None
        self._short_stop = None
        self._direction = 1


class ZlsmaChandelierPctBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zlsma_length: PositiveInt = 130
    zlsma_offset: int = 0
    atr_period: PositiveInt = 1
    atr_multiplier: PositiveFloat = 2.0
    use_close_extremums: bool = True
    long_take_profit_pct: PositiveFloat = 2.0
    long_stop_loss_pct: PositiveFloat = 2.0
    short_take_profit_pct: PositiveFloat = 2.0
    short_stop_loss_pct: PositiveFloat = 2.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 15


class ZlsmaChandelierPctBracketFlip(Strategy):
    """ZLSMA trend filter with Chandelier Exit signals and percent brackets.

    FMZ index 5643 (零滞后叠加移动平均线结合悬臂线出口交易策略Zero-Lag-Overlapping-Moving-Average-with-Chandelier-Exit-Trading-Strategy.md).
    Long when ``close > zlsma`` and CE buy; short when ``close < zlsma`` and CE sell.
    Brackets use fixed ``position_avg_price`` percent TP/SL; signal exits require both
    ZLSMA cross and opposite CE flip. Source ``period: 3m`` → ``3-MINUTE-LAST-EXTERNAL``.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (replaces
    percent-of-equity sizing). Signal exits and reversals close reduce-only first;
    a same-bar entry opens only once flat with no working orders. A bracket hit
    cancels orders and latches reduce-only closes until actually flat; after a
    restart without bracket state the brackets are rebuilt from the actual
    average fill.
    """

    def __init__(self, config: ZlsmaChandelierPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.zlsma_offset < 0 or config.zlsma_offset >= config.zlsma_length:
            raise ValueError("zlsma_offset must be in [0, zlsma_length)")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        for name in ("long_stop_loss_pct", "short_stop_loss_pct"):
            if not 0.01 <= getattr(config, name) < 100.0:
                raise ValueError(f"{name} must be in [0.01, 100)")
        self._pending_entry: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.zlsma_length))
        self._lsma_history: deque[float] = deque(maxlen=int(config.zlsma_length))
        self._ce = _ChandelierExit(
            atr_period=int(config.atr_period),
            atr_multiplier=float(config.atr_multiplier),
            use_close=config.use_close_extremums,
        )
        self._entry_price = 0.0
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0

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
        snapshot = self._advance(bar, trade=True)
        # A staged entry that could not open before the next bar is stale.
        self._pending_entry = None

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        unprotected = not self._rebuild_brackets_if_missing(is_long, is_short)
        bracket_hit = (is_long and self._long_bracket_hit(high, low)) or (
            is_short and self._short_bracket_hit(high, low)
        )
        if self._exit_pending or unprotected or bracket_hit:
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return
        if snapshot is None or self._has_pending():
            return

        position_open = is_long or is_short
        close_sent = False
        if snapshot["exit_long"] and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            close_sent = True
            is_long = False
        elif snapshot["exit_short"] and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            close_sent = True
            is_short = False

        if snapshot["enter_long"] and not is_long:
            self._open_or_stage(
                OrderSide.BUY, close, position_open=position_open, close_sent=close_sent,
            )
        elif snapshot["enter_short"] and not is_short:
            self._open_or_stage(
                OrderSide.SELL, close, position_open=position_open, close_sent=close_sent,
            )

    def _open(self, side: OrderSide, price: float) -> None:
        if not self._enter(side, price):
            return
        self._entry_price = price
        if side == OrderSide.BUY:
            self._set_long_brackets(price)
        else:
            self._set_short_brackets(price)

    def _rebuild_brackets_if_missing(self, is_long: bool, is_short: bool) -> bool:
        """Rebuild missing brackets (e.g. after restart) from the actual average fill.

        Returns False when a position is open but no stop can be derived, so the
        caller fails closed through the exit latch.
        """
        if is_long and self._long_sl > 0.0 or is_short and self._short_sl > 0.0:
            return True
        if not (is_long or is_short):
            return True
        average = self._average_entry()
        if average <= 0.0:
            return False
        self._entry_price = average
        if is_long:
            self._set_long_brackets(average)
        else:
            self._set_short_brackets(average)
        return True

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        lsma = _linear_regression(self._closes, int(self.config.zlsma_offset))
        if lsma is None:
            return None
        self._lsma_history.append(lsma)
        if len(self._lsma_history) < int(self.config.zlsma_length):
            return None
        lsma2 = _linear_regression(self._lsma_history, int(self.config.zlsma_offset))
        if lsma2 is None:
            return None
        zlsma = lsma + (lsma - lsma2)

        ce = self._ce.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=close,
        )
        if not trade:
            return None

        return {
            "enter_long": close > zlsma and ce.buy,
            "enter_short": close < zlsma and ce.sell,
            "exit_long": close < zlsma and ce.sell,
            "exit_short": close > zlsma and ce.buy,
        }

    def _set_long_brackets(self, entry: float) -> None:
        tp_ratio = float(self.config.long_take_profit_pct) / 100.0
        sl_ratio = float(self.config.long_stop_loss_pct) / 100.0
        self._long_tp = entry * (1.0 + tp_ratio)
        self._long_sl = entry * (1.0 - sl_ratio)

    def _set_short_brackets(self, entry: float) -> None:
        tp_ratio = float(self.config.short_take_profit_pct) / 100.0
        sl_ratio = float(self.config.short_stop_loss_pct) / 100.0
        self._short_tp = entry * (1.0 - tp_ratio)
        self._short_sl = entry * (1.0 + sl_ratio)

    def _long_bracket_hit(self, high: float, low: float) -> bool:
        if self._long_tp > 0.0 and high >= self._long_tp:
            return True
        return self._long_sl > 0.0 and low <= self._long_sl

    def _short_bracket_hit(self, high: float, low: float) -> bool:
        if self._short_tp > 0.0 and low <= self._short_tp:
            return True
        return self._short_sl > 0.0 and high >= self._short_sl

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._long_tp = self._long_sl = self._short_tp = self._short_sl = 0.0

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

    def _average_entry(self) -> float:
        return max((float(p.avg_px_open) for p in self._open_positions()), default=0.0)

    # ------------------------------------------------------------ risk exits

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_entry = None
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
        self._try_pending_entry()

    def on_order_canceled(self, event) -> None:
        self._try_pending_entry()

    # --------------------------------------------------------------- openings

    def _open_or_stage(
        self, side: OrderSide, price: float, *, position_open: bool, close_sent: bool,
    ) -> None:
        """Open from flat, or close reduce-only first and open only once flat."""
        if not position_open:
            self._open(side, price)
            return
        self._pending_entry = (side, price)
        if not close_sent:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        # The close may already have filled synchronously (backtest), before staging.
        self._try_pending_entry()

    def _try_pending_entry(self) -> None:
        pending = self._pending_entry
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_entry = None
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
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._lsma_history.clear()
        self._ce.reset()
        self._clear_brackets()
        self._pending_entry = None
        self._exit_pending = False
