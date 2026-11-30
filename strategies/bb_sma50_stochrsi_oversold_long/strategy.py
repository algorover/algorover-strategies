from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class BbSma50StochrsiOversoldLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ma_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    stoch_length: PositiveInt = 14
    smooth_k: PositiveInt = 3
    smooth_d: PositiveInt = 3
    oversold: PositiveFloat = 20.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbSma50StochrsiOversoldLong(Strategy):
    """BB lower pierce with SMA50 trend and StochRSI oversold — long only.

    FMZ index 5001 (移动布林线策略-Modified-Bollinger-Bands-Strategy.md).
    Executable Pine: long when ``close < lowerBB`` and ``close > SMA(50)`` and
    ``k < oversold``; ``strategy.close`` when ``close > upperBB``. StochRSI uses
    Pine ``stoch(rsi, rsi, rsi, kLength)`` smoothed by ``dLength``. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. A positive entry-relative loss
    stop is reduce-only, and opening orders use managed capital-fraction sizing.
    """

    def __init__(self, config: BbSma50StochrsiOversoldLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._trend_ma = SimpleMovingAverage(int(config.ma_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._rsi_window: deque[float] = deque(maxlen=int(config.stoch_length))
        self._k_window: deque[float] = deque(maxlen=int(config.smooth_k))
        self._prev_k: float | None = None
        self._entry_price = 0.0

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
        long_sig, exit_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if exit_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._entry_price = 0.0
        elif is_long:
            self._refresh_entry_price_from_position()
            if (
                self._entry_price > 0.0
                and close
                <= self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            ):
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
        elif long_sig and not is_long and not self._has_pending():
            self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._trend_ma.update_raw(close)
        rsi = self._rsi.update(close)
        k: float | None = None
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

        bb_len = int(self.config.bb_length)
        if (
            len(self._closes) < bb_len
            or not self._trend_ma.initialized
            or k is None
        ):
            return None

        window = list(self._closes)
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev
        trend = float(self._trend_ma.value)
        long_sig = close < lower and close > trend and k < float(self.config.oversold)
        exit_sig = close > upper
        self._prev_k = k
        if not trade:
            return False, False
        return long_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _refresh_entry_price_from_position(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            self._entry_price = float(positions[0].avg_px_open)

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._entry_price = price

    def _qty(self, price: float):
        assert self.instrument is not None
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
                contract_multiplier=float(self.instrument.multiplier),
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
                contract_multiplier=float(self.instrument.multiplier),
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
                strategy_slug="bb-sma50-stochrsi-oversold-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-sma50-stochrsi-oversold-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._entry_price = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._trend_ma.reset()
        self._rsi.reset()
        self._rsi_window.clear()
        self._k_window.clear()
        self._prev_k = None
        self._entry_price = 0.0
