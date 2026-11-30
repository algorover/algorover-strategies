from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def wma_value(values: tuple[float, ...], length: int) -> float:
    window = values[-length:]
    weights = range(1, length + 1)
    return sum(v * w for v, w in zip(window, weights)) / sum(weights)


class DiffSumWmaReversalLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sum_length: PositiveInt = 5
    signal_wma_length: PositiveInt = 3
    ff_min_abs: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 0.095
    stop_loss_pct: PositiveFloat = 0.095
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.31
    warmup_days: PositiveInt = 30


class DiffSumWmaReversalLong(Strategy):
    """Long-only reversal when diff-sum crosses its WMA from below.

    FMZ index 3658 (Reverse-Trading-Strategy-Based-on-Overlapping-Price-Differentials.md).
    ``ff = sum(close-close[1], Length)``; long when ``ff`` and ``wma(ff)`` cross up
    from negative with ``abs(ff)`` filter; close long on symmetric bear cross.
    Pine has no short entry. Brackets: ``profit/loss = close*pct/1000`` (9.5%).
    Source ``period: 10m`` → ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); lengths
    rescaled 30→5, 15→3; ``ff_min_abs`` scaled 20→3.

    Changelog 2026-08-17: initial port; 10m→1h remap with length scaling.
    """

    def __init__(self, config: DiffSumWmaReversalLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        sum_len = int(config.sum_length)
        sig_len = int(config.signal_wma_length)
        history = sum_len + sig_len + 2
        self._diffs: deque[float] = deque(maxlen=history)
        self._ff_series: deque[float] = deque(maxlen=history)
        self._last_close: float | None = None
        self._prev_ff: float | None = None
        self._prev_dd1: float | None = None
        self._entry_price: float | None = None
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
        state = self._advance(bar, trade=False)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        bull, bear = state if state is not None else (False, False)
        hit = self._entry_price is None
        if is_long and self._entry_price is not None:
            tp = self._entry_price * (1.0 + float(self.config.take_profit_pct))
            sl = self._entry_price * (1.0 - float(self.config.stop_loss_pct))
            hit = high >= tp or low <= sl
        if self._exit_pending or (is_long and (hit or bear)):
            self._exit_pending = True
            self.cancel_all_orders(iid)
            if is_long:
                self.close_all_positions(iid, reduce_only=True)
            elif not self._has_pending():
                self._entry_price = None
                self._exit_pending = False
            return
        if self._has_pending():
            return
        if bull and not is_long:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        if self._last_close is None:
            self._last_close = close
            return None
        diff = close - self._last_close
        self._last_close = close
        self._diffs.append(diff)

        sum_len = int(self.config.sum_length)
        if len(self._diffs) < sum_len:
            return None
        ff = sum(list(self._diffs)[-sum_len:])
        self._ff_series.append(ff)

        sig_len = int(self.config.signal_wma_length)
        if len(self._ff_series) < sig_len:
            self._prev_ff = ff
            return None
        dd1 = wma_value(tuple(self._ff_series), sig_len)

        bull = False
        bear = False
        if self._prev_ff is not None and self._prev_dd1 is not None:
            bull = (
                ff < 0.0
                and dd1 < 0.0
                and self._prev_ff < self._prev_dd1
                and ff > dd1
                and abs(ff) > float(self.config.ff_min_abs)
            )
            bear = (
                ff > 0.0
                and dd1 > 0.0
                and self._prev_ff > self._prev_dd1
                and ff < dd1
                and abs(ff) > float(self.config.ff_min_abs)
            )

        self._prev_ff = ff
        self._prev_dd1 = dd1
        return bull, bear

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self._entry_price = price
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="diff-sum-wma-reversal-long", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="diff-sum-wma-reversal-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._diffs.clear()
        self._ff_series.clear()
        self._last_close = None
        self._prev_ff = None
        self._prev_dd1 = None
        self._entry_price = None
