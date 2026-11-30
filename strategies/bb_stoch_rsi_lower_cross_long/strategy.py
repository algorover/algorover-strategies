from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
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


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self._length:
                return None
            self._avg_gain = sum(self._seed_gains) / self._length
            self._avg_loss = sum(self._seed_losses) / self._length
        else:
            weight = self._length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self._length
            self._avg_loss = (self._avg_loss * weight + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        elif self._avg_gain == 0.0:
            self.value = 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None
        self.value = None


class BbStochRsiLowerCrossLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 2400
    bb_up_mult: PositiveFloat = 2.0
    bb_low_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 672
    stoch_length: PositiveInt = 672
    smooth_k: PositiveInt = 144
    smooth_d: PositiveInt = 144
    initial_capital: PositiveFloat
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30


class BbStochRsiLowerCrossLong(Strategy):
    """BB lower crossover plus StochRSI K/D golden cross — long only.

    FMZ index 4474 (布林带和Stoch-RSI交易策略Bollinger-Band-and-Stoch-RSI-Trading-Strategy.md).
    Executable Pine: ``longcond = crossover(close, lower) and crossover(k, d)``;
    ``strategy.entry("BUY", strategy.long, stop=close)`` else ``strategy.cancel``;
    ``strategy.close("BUY")`` when ``crossunder(close, upper) or close > upper or
    crossunder(close, basis)``. ``stop=close`` fills at the signal close, so this
    port uses a market buy. Unused Pine ``rsi(close, 6)`` / oversold-overbought /
    month-day inputs are not wired into ``strategy.entry``. Source ``period: 2d``
    (Binance no 2d) → ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled ×48
    (2d/1h) to keep the same lookback window.
    """

    def __init__(self, config: BbStochRsiLowerCrossLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_window: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_window: deque[float] = deque(maxlen=int(config.smooth_k))
        self._d_window: deque[float] = deque(maxlen=int(config.smooth_d))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_basis: float | None = None
        self._prev_k: float | None = None
        self._prev_d: float | None = None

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
        if signals is None:
            return
        long_sig, close_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()

        if is_long:
            entry_price = self._actual_entry_price()
            if entry_price is not None:
                stop_price = entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
                if bar.low.as_double() <= stop_price:
                    self.close_all_positions(trade_id, reduce_only=True)
                    return

        if long_sig and not is_long:
            if not self._has_pending():
                self._enter(close)
        if close_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_basis = self._prev_basis
        prev_k = self._prev_k
        prev_d = self._prev_d

        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        bands_ready = len(self._closes) >= bb_len
        basis = upper = lower = 0.0
        if bands_ready:
            window = list(self._closes)
            basis = sum(window) / bb_len
            stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
            upper = basis + float(self.config.bb_up_mult) * stdev
            lower = basis - float(self.config.bb_low_mult) * stdev

        rsi = self._rsi.update(close)
        k = d = None
        if rsi is not None:
            self._rsi_window.append(rsi)
            stoch_len = int(self.config.stoch_length)
            if len(self._rsi_window) >= stoch_len:
                lo = min(self._rsi_window)
                hi = max(self._rsi_window)
                raw = 50.0 if hi <= lo else 100.0 * (rsi - lo) / (hi - lo)
                self._k_window.append(raw)
                if len(self._k_window) >= int(self.config.smooth_k):
                    k = sum(self._k_window) / len(self._k_window)
                    self._d_window.append(k)
                    if len(self._d_window) >= int(self.config.smooth_d):
                        d = sum(self._d_window) / len(self._d_window)

        if bands_ready:
            self._prev_close = close
            self._prev_lower = lower
            self._prev_upper = upper
            self._prev_basis = basis
        if k is not None and d is not None:
            self._prev_k = k
            self._prev_d = d

        if (
            not bands_ready
            or k is None
            or d is None
            or prev_close is None
            or prev_lower is None
            or prev_upper is None
            or prev_basis is None
            or prev_k is None
            or prev_d is None
        ):
            return None

        bbbuy = _crossed_over(prev_close, prev_lower, close, lower)
        bbsell = (
            _crossed_under(prev_close, prev_upper, close, upper)
            or close > upper
            or _crossed_under(prev_close, prev_basis, close, basis)
        )
        srsibuy = _crossed_over(prev_k, prev_d, k, d)
        long_sig = bbbuy and srsibuy
        if not trade:
            return False, False
        return long_sig, bbsell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        return True

    def _actual_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        average = float(positions[0].avg_px_open)
        return average if average > 0.0 else None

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
                strategy_slug="bb-stoch-rsi-lower-cross-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-stoch-rsi-lower-cross-long",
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
        self._rsi_window.clear()
        self._k_window.clear()
        self._d_window.clear()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._prev_basis = None
        self._prev_k = None
        self._prev_d = None
