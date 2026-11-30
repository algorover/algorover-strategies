from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import log

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BotvenkoEmaProtectionFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    histogram_period: PositiveInt = 60
    sell_level: float = 0.0065
    buy_level: float = 0.0
    long_retry_level: float = -0.493
    long_close_up_level: float = 2.0
    long_close_down_level: float = -1.5
    short_retry_level: float = 1.26
    short_close_level: float = -5.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30


class BotvenkoEmaProtectionFlip(Strategy):
    """Botvenko log-return crosses filtered by stacked EMA protection belt.

    FMZ index 5238 (Adaptive-Botvenko-Indicator-Long-Short-Strategy.md). Computes
    ``y = log(close) - log(close[nn])`` with nn=60; long/short entries on threshold
    crosses gated by EMA21>55>89>144 or the neutral/chop belt; multiple Pine entry
    IDs collapse to NETTING flip semantics. Source ``period: 1m`` maps to
    ``1-MINUTE-LAST-EXTERNAL``. Backtest date window omitted (always active).
    """

    def __init__(self, config: BotvenkoEmaProtectionFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        period = int(config.histogram_period)
        self._closes: deque[float] = deque(maxlen=period + 2)
        self._ema21 = ExponentialMovingAverage(21)
        self._ema55 = ExponentialMovingAverage(55)
        self._ema89 = ExponentialMovingAverage(89)
        self._ema144 = ExponentialMovingAverage(144)
        self._prev_y: float | None = None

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

        prior_y = self._prev_y
        state = self._advance(bar, trade=True)
        if state is None or prior_y is None:
            return

        y = state["y"]
        long_allowed = state["g_v"] == 3 or state["y_v"] == 2
        short_allowed = state["r_v"] == -2 or state["y_v"] == 2
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._loss_exit_hit(is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if is_long or is_short:
            if self._should_exit_long(y, prior_y, state):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            elif self._should_exit_short(y, prior_y, state):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False

        if self._has_pending():
            return

        if long_allowed and _crossed_over(prior_y, float(self.config.buy_level), y, float(self.config.buy_level)):
            self._flip(OrderSide.BUY)
        elif long_allowed and _crossed_under(
            prior_y,
            float(self.config.long_retry_level),
            y,
            float(self.config.long_retry_level),
        ):
            self._flip(OrderSide.BUY)
        elif short_allowed and _crossed_under(
            prior_y,
            float(self.config.sell_level),
            y,
            float(self.config.sell_level),
        ):
            self._flip(OrderSide.SELL)
        elif short_allowed and _crossed_over(
            prior_y,
            float(self.config.short_retry_level),
            y,
            float(self.config.short_retry_level),
        ):
            self._flip(OrderSide.SELL)

    def _should_exit_long(self, y: float, prior_y: float, state: dict[str, float]) -> bool:
        deadline_up = _crossed_over(
            prior_y,
            float(self.config.long_close_up_level),
            y,
            float(self.config.long_close_up_level),
        )
        deadline_down = _crossed_under(
            prior_y,
            float(self.config.long_close_down_level),
            y,
            float(self.config.long_close_down_level),
        )
        regime_exit = state["r_v"] == -2
        return deadline_up or deadline_down or regime_exit

    def _should_exit_short(self, y: float, prior_y: float, state: dict[str, float]) -> bool:
        deadline = _crossed_under(
            prior_y,
            float(self.config.short_close_level),
            y,
            float(self.config.short_close_level),
        )
        regime_exit = state["g_v"] == 3
        return deadline or regime_exit

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema21.update_raw(close)
        self._ema55.update_raw(close)
        self._ema89.update_raw(close)
        self._ema144.update_raw(close)

        period = int(self.config.histogram_period)
        if len(self._closes) <= period:
            return None
        if not all(
            indicator.initialized
            for indicator in (self._ema21, self._ema55, self._ema89, self._ema144)
        ):
            return None

        anchor = self._closes[-period - 1]
        if anchor <= 0.0 or close <= 0.0:
            return None
        y = log(close) - log(anchor)
        ema21 = float(self._ema21.value)
        ema55 = float(self._ema55.value)
        ema89 = float(self._ema89.value)
        ema144 = float(self._ema144.value)
        long_st = ema21 > ema55 > ema89 > ema144
        short_st = ema21 < ema55 < ema89 < ema144
        g_v = 3.0 if long_st else 0.0
        r_v = -2.0 if short_st else 0.0
        y_v = 2.0 if not long_st and not short_st else 0.0

        if trade:
            self._prev_y = y
        else:
            self._prev_y = y
        return {"y": y, "g_v": g_v, "r_v": r_v, "y_v": y_v}

    def _flip(self, side: OrderSide) -> None:
        if side == OrderSide.BUY:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open(side)
        else:
            if self.portfolio.is_net_long(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._open(side)

    def _open(self, side: OrderSide) -> None:
        price = float(self._closes[-1])
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="botvenko-ema-protection-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="botvenko-ema-protection-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None:
            return False
        if entry_price <= 0.0:
            return False
        current_price = float(self._closes[-1])
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and current_price <= entry_price * (1.0 - stop_fraction)) or (
            is_short and current_price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema21.reset()
        self._ema55.reset()
        self._ema89.reset()
        self._ema144.reset()
        self._prev_y = None
