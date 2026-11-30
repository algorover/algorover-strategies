from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbUpperCrossRsiShortTrailConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_entry_max: float = 70.0
    rsi_exit_min: float = 70.0
    trail_short_pct: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbUpperCrossRsiShortTrail(Strategy):
    """Short on upper-band breakout before RSI overbought with trailing stop.

    FMZ index 4448 (布林带下叉RSI回调交易策略Trading-Strategy-of-Short-Selling-When-
    Bollinger-Band-Crosses-Below-Price-with-RSI-Callback.md). Pine short entry:
    ``crossover(close, upper) and RSI < 70``; exit when ``crossover(upper, close)``
    and ``RSI > 70`` (Pine attaches the trailed limit only on that exit bar). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-19: remove always-on trailing stop; Pine only uses the trail
  as the exit limit when the band pullback + RSI exit signal fires.
    """

    def __init__(self, config: BbUpperCrossRsiShortTrailConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(self.config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None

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
        close = bar.close.as_double()
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        entry, exit_sig = signals
        average_open_price = self._average_open_price()
        if is_short and average_open_price is not None:
            stop_price = average_open_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            if bar.high.as_double() >= stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
        if is_short and exit_sig and not self._has_pending():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False
        if entry and not is_short and not self._has_pending():
            self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            if bands is not None:
                _, upper, _ = bands
                self._prev_upper = upper
            self._prev_close = close
            return None
        _, upper, _ = bands
        rsi = float(self._rsi.value)
        entry = exit_sig = False
        if trade and prev_close is not None and prev_upper is not None:
            entry = (
                crossed_over(prev_close, prev_upper, close, upper)
                and rsi < float(self.config.rsi_entry_max)
            )
            exit_sig = (
                crossed_under(prev_close, prev_upper, close, upper)
                and rsi > float(self.config.rsi_exit_min)
            )
        self._prev_close = close
        self._prev_upper = upper
        if not trade:
            return None
        return entry, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-upper-cross-rsi-short-trail",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-cross-rsi-short-trail",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._prev_close = None
        self._prev_upper = None
