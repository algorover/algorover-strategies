from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    @property
    def initialized(self) -> bool:
        return len(self._values) == self.period

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if not self.initialized:
            return None
        return sum(self._values) / self.period

    def history(self) -> tuple[float, ...]:
        return tuple(self._values)


class _Ema:
    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _PvtMacd:
    """MACD(12,26,9) on cumulative PVT."""

    def __init__(self) -> None:
        self._pvt = 0.0
        self._prev_close: float | None = None
        self._fast = _Ema(12)
        self._slow = _Ema(26)
        self._signal = _Ema(9)
        self.macd_line = 0.0
        self.signal_line = 0.0

    @property
    def initialized(self) -> bool:
        return self._signal.value is not None

    def update(self, close: float, volume: float) -> None:
        if self._prev_close is not None:
            change = close - self._prev_close
            sign = 1.0 if change > 0.0 else -1.0 if change < 0.0 else 0.0
            self._pvt += sign * volume
        self._prev_close = close
        fast = self._fast.update(self._pvt)
        slow = self._slow.update(self._pvt)
        self.macd_line = fast - slow
        self.signal_line = self._signal.update(self.macd_line)


def _rising(values: tuple[float, ...], length: int = 2) -> bool:
    if len(values) < length:
        return False
    seq = values[:length]
    return all(seq[i] > seq[i + 1] for i in range(length - 1))


def _falling(values: tuple[float, ...], length: int = 2) -> bool:
    if len(values) < length:
        return False
    seq = values[:length]
    return all(seq[i] < seq[i + 1] for i in range(length - 1))


class AccumulationSmaPvtStanceFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 30
    warmup_days: PositiveInt = 90


class AccumulationSmaPvtStanceFlip(Strategy):
    """SMA stack plus PVT-MACD accumulation entry and bearish exit flips.

    FMZ index 5585 (Accumulation-Stage-Identifier-and-Trading-Strategy.md).
    Pine ``allup``: close > SMA200, SMA50 > SMA90, ``rising(high,2)``,
    ``rising(SMA200,2)``, PVT-MACD line > signal. ``alldwn``: MACD line < signal,
    ``falling(low,2)``, close down and bearish candle. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. 2026-08-21 review: ``ta.rising/falling(_,2)`` uses
    two bars (one comparison), not three.
    """

    def __init__(self, config: AccumulationSmaPvtStanceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma50 = _Sma(50)
        self._sma90 = _Sma(90)
        self._sma200 = _Sma(200)
        self._highs: deque[float] = deque(maxlen=2)
        self._lows: deque[float] = deque(maxlen=2)
        self._closes: deque[float] = deque(maxlen=2)
        self._sma200_hist: deque[float] = deque(maxlen=2)
        self._pvt_macd = _PvtMacd()
        self._entry_price = 0.0
        self._hold_bars = 0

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
        if signals is None or self._has_pending():
            return
        allup, alldwn = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if allup and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.BUY, close)
        elif alldwn and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk_state()
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()

        self._highs.appendleft(high)
        self._lows.appendleft(low)
        self._closes.appendleft(close)
        sma50 = self._sma50.update(close)
        sma90 = self._sma90.update(close)
        sma200 = self._sma200.update(close)
        self._pvt_macd.update(close, volume)
        if sma200 is not None:
            self._sma200_hist.appendleft(sma200)

        if (
            sma50 is None
            or sma90 is None
            or sma200 is None
            or not self._pvt_macd.initialized
            or len(self._highs) < 2
            or len(self._lows) < 2
            or len(self._sma200_hist) < 2
            or len(self._closes) < 2
        ):
            return None

        buyvolhigh = self._pvt_macd.macd_line > self._pvt_macd.signal_line
        sellvolhigh = self._pvt_macd.macd_line < self._pvt_macd.signal_line
        matwohun = close > sma200
        mafentry = sma50 > sma90
        higheshigh = _rising(tuple(self._highs))
        twohunraise = _rising(tuple(self._sma200_hist))
        allup = matwohun and mafentry and higheshigh and twohunraise and buyvolhigh

        lowestlow = _falling(tuple(self._lows))
        prev_close = self._closes[1]
        alldwn = sellvolhigh and lowestlow and close < prev_close and close < open_
        return allup, alldwn

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _mark_entry(self, price: float) -> None:
        self._entry_price = float(price)
        self._hold_bars = 0

    def _clear_risk_state(self) -> None:
        self._entry_price = 0.0
        self._hold_bars = 0

    def _risk_exit(self, close: float, *, is_long: bool) -> bool:
        if self._entry_price <= 0.0 or close <= 0.0:
            return False
        stop_ratio = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            stop_hit = close <= self._entry_price * (1.0 - stop_ratio)
        else:
            stop_hit = close >= self._entry_price * (1.0 + stop_ratio)
        return stop_hit or self._hold_bars >= int(self.config.max_hold_bars)

    def _flatten_if_risk_exit(self, close: float, *, is_long: bool, is_short: bool) -> bool:
        if not (is_long or is_short):
            return False
        self._hold_bars += 1
        if not self._risk_exit(close, is_long=is_long):
            return False
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._clear_risk_state()
        return True

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._mark_entry(price)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="accumulation-sma-pvt-stance-flip", error=exc,
                instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="accumulation-sma-pvt-stance-flip", instrument_id=str(self.config.instrument_id),
            context={"initial_capital": decision.initial_capital, "leverage": decision.leverage,
                     "order_fraction": decision.order_fraction, "target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma50 = _Sma(50)
        self._sma90 = _Sma(90)
        self._sma200 = _Sma(200)
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._sma200_hist.clear()
        self._pvt_macd = _PvtMacd()
        self._clear_risk_state()
