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
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema34-bullish-engulf-rsi-vol-long"


@dataclass(frozen=True)
class _Ohlc:
    open: float
    high: float
    low: float
    close: float


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self._period:
                return None
            self.value = sum(self._seed) / self._period
            return self.value
        alpha = 2.0 / (self._period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class Ema34BullishEngulfRsiVolLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 34
    rsi_length: PositiveInt = 14
    rsi_entry_min: PositiveFloat = 50.0
    rsi_overbought: PositiveFloat = 70.0
    atr_length: PositiveInt = 14
    stop_atr_mult: PositiveFloat = 1.0
    take_profit_atr_mult: PositiveFloat = 1.5
    volume_ma_length: PositiveInt = 20
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema34BullishEngulfRsiVolLong(Strategy):
    """EMA34 trend long with bear-bull-bull pattern, RSI, volume, and ATR brackets.

    FMZ index 5721 (Advanced-Momentum-EMA-Trend-Following-with-RSI-Overbought-Oversold-
    Trading-Strategy.md). Long when ``close > ema34``, bullish-bearish-bullish bar pattern,
    ``rsi > 50``, and volume above 20-bar average. Exit on ``rsi > 70`` or ATR stop.
    Brackets at 1.0×/1.5× ATR. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Review 2026-08-21: run ``_advance`` before exit checks so RSI/brackets use the current bar.

    Managed runtime contract (V3): one long position; the opening is sized by the
    shared capital-fraction decision against the Runtime exposure snapshot and the
    ATR bracket is fixed from the signal close only when the order is submitted (or
    rebuilt from the actual average fill and current ATR when unknown). Exits cancel
    orders and latch reduce-only closes until actually flat with no pending orders.
    """

    def __init__(self, config: Ema34BullishEngulfRsiVolLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_atr_mult < 0.001:
            raise ValueError("stop_atr_mult must be >= 0.001")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _PineEma(int(config.ema_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._bars: deque[_Ohlc] = deque(maxlen=3)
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)

        long_entry, _ = self._advance(bar, trade=True)

        if is_long and self._stop_price <= 0.0:
            self._rebuild_brackets()
        if self._exit_pending:
            self._latch_exit()
            return
        if is_long:
            rsi_exit = self._rsi.initialized and self._rsi.value > float(self.config.rsi_overbought)
            if (
                self._stop_price <= 0.0
                or low <= self._stop_price
                or high >= self._take_profit_price
                or rsi_exit
            ):
                self._clear_brackets()
                self._latch_exit()
                return

        if self._has_pending() or is_long:
            return

        atr_val = self._atr.value
        if long_entry and atr_val is not None and self._enter(OrderSide.BUY, close):
            self._stop_price = close - float(self.config.stop_atr_mult) * atr_val
            self._take_profit_price = close + float(self.config.take_profit_atr_mult) * atr_val

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        ema_val = self._ema.update(close)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        self._volumes.append(volume)
        self._bars.append(_Ohlc(open_, high, low, close))

        if (
            ema_val is None
            or not self._rsi.initialized
            or len(self._bars) < 3
            or len(self._volumes) < int(self.config.volume_ma_length)
        ):
            return False, False

        b0, b1, b2 = self._bars[-1], self._bars[-2], self._bars[-3]
        pattern = (
            b0.close > b0.open
            and b1.close < b1.open
            and b2.close > b2.open
            and b0.close > ema_val
            and self._rsi.value > float(self.config.rsi_entry_min)
        )
        vol_avg = sum(self._volumes) / len(self._volumes)
        vol_ok = volume > vol_avg
        long_entry = pattern and vol_ok
        if not trade:
            return False, False
        return long_entry, False

    def _rebuild_brackets(self) -> None:
        """Recreate an unknown ATR bracket from the actual average fill price."""
        atr_val = self._atr.value
        if atr_val is None:
            return
        for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            average = float(position.avg_px_open)
            if average > 0.0:
                stop_mult = float(self.config.stop_atr_mult)
                take_profit_mult = float(self.config.take_profit_atr_mult)
                self._stop_price = average - stop_mult * atr_val
                self._take_profit_price = average + take_profit_mult * atr_val
                return

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self._volumes.clear()
        self._bars.clear()
        self._clear_brackets()
        self._exit_pending = False
