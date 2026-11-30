from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _linreg(values: list[float]) -> float:
    count = len(values)
    if count == 0:
        return 0.0
    if count == 1:
        return values[0]
    xs = list(range(count))
    x_mean = (count - 1) / 2.0
    y_mean = sum(values) / count
    num = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, values, strict=True))
    den = sum((x - x_mean) ** 2 for x in xs)
    slope = 0.0 if den == 0 else num / den
    intercept = y_mean - slope * x_mean
    return intercept + slope * (count - 1)


def _wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(v * w for v, w in zip(window, weights, strict=True)) / sum(weights)


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def _pine_hma3(closes: deque[float], length: int) -> float | None:
    p = max(1, length // 2)
    p3 = max(1, p // 3)
    p2 = max(1, p // 2)
    if len(closes) < p:
        return None
    items = list(closes)
    wma1 = _wma_last(deque(items[-p3:], maxlen=p3), p3)
    wma2 = _wma_last(deque(items[-p2:], maxlen=p2), p2)
    wma3 = _wma_last(deque(items[-p:], maxlen=p), p)
    if wma1 is None or wma2 is None or wma3 is None:
        return None
    raw = wma1 * 3.0 - wma2 - wma3
    tail = deque([raw], maxlen=p)
    return _wma_last(tail, p)


class AdaptiveVrsiLinregHmaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    htf_spec: str = "1-HOUR-LAST-EXTERNAL"
    wma_min: PositiveInt = 10
    ema_min: PositiveInt = 1
    hma_length: PositiveInt = 24
    hma_shift: PositiveInt = 1
    linreg_length: PositiveInt = 25
    stop_loss_pct: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 90


class AdaptiveVrsiLinregHmaLong(Strategy):
    """Adaptive volume-RSI zero cross or linreg/HMA3 long with bracket exit.

    FMZ index 4733 (智能量化低点反转策略Smart-Quantitative-Bottom-Reversal-Trading-Strategy.md).
    Pine: ``crossover(zx,0) or crossover(linreg,b)`` long; four partial ``strategy.exit``
    legs collapsed to single 5% TP / 10% SL bracket (honest bar substitute).
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL`` with ``1-HOUR`` HTF feed.
    4h ``len55=18``, ``len100=2`` from Pine min inputs on 4h multiplier.
    """

    def __init__(self, config: AdaptiveVrsiLinregHmaLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.htf_bar_type = _derive_bar_type(config.instrument_id, config.htf_spec)
        self._wma_len = max(1, round(float(config.wma_min) / 4.0 * 7.0))
        self._ema_len = max(1, round(float(config.ema_min) / 4.0 * 7.0))
        self._htf_closes: deque[float] = deque(maxlen=int(config.hma_length) * 4)
        self._htf_b_history: deque[float] = deque(maxlen=int(config.hma_shift) + 4)
        self._vrsi_cum = 0.0
        self._prev_htf_close: float | None = None
        self._vrsi_history: deque[float] = deque(maxlen=self._wma_len + 4)
        self._prev_vrsi = 0.0
        self._prev_pp = 0.0
        self._ema_d: float | None = None
        self._prev_zx = 0.0
        self._signal_closes: deque[float] = deque(maxlen=int(config.linreg_length))
        self._prev_linreg: float | None = None
        self._prev_b: float | None = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.htf_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.htf_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar):
            if data.bar_type == self.htf_bar_type:
                self._update_htf(data)
            elif data.bar_type == self.signal_bar_type:
                self._advance_signal(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.htf_bar_type:
            self._update_htf(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        entry_sig = self._advance_signal(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        if is_long and self._entry_price > 0.0:
            if low <= self._stop_price or high >= self._take_profit_price:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = 0.0
                return
        if entry_sig and not is_long:
            self._enter(close)

    def _update_htf(self, bar: Bar) -> None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        if self._prev_htf_close is not None:
            change = close - self._prev_htf_close
            self._vrsi_cum += change * volume
        self._prev_htf_close = close
        self._htf_closes.append(close)
        hma3 = _pine_hma3(self._htf_closes, int(self.config.hma_length))
        if hma3 is not None:
            self._htf_b_history.append(hma3)

    def _advance_signal(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._vrsi_history.append(self._vrsi_cum)
        pp = _wma_last(self._vrsi_history, self._wma_len)
        entry_sig = False
        if pp is not None and len(self._vrsi_history) >= self._wma_len + 1:
            d = self._prev_vrsi - self._prev_pp
            self._ema_d = _ema_next(self._ema_d, d, self._ema_len)
            zx = (-self._ema_d) if self._ema_d is not None else 0.0
            self._signal_closes.append(close)
            linreg_val = None
            if len(self._signal_closes) >= int(self.config.linreg_length):
                linreg_val = _linreg(list(self._signal_closes))
            shift = int(self.config.hma_shift)
            b_val = None
            if len(self._htf_b_history) > shift:
                b_val = list(self._htf_b_history)[-(shift + 1)]
            if trade and self._ema_d is not None:
                zx_cross = self._prev_zx <= 0.0 < zx
                linreg_cross = False
                if (
                    linreg_val is not None
                    and self._prev_linreg is not None
                    and b_val is not None
                    and self._prev_b is not None
                ):
                    linreg_cross = self._prev_linreg <= self._prev_b and linreg_val > b_val
                entry_sig = zx_cross or linreg_cross
            self._prev_vrsi = self._vrsi_cum
            self._prev_pp = pp
            self._prev_zx = zx if self._ema_d is not None else self._prev_zx
            if linreg_val is not None:
                self._prev_linreg = linreg_val
            if b_val is not None:
                self._prev_b = b_val
        return entry_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        tp_frac = float(self.config.take_profit_pct) / 100.0
        self._stop_price = price * (1.0 - stop_frac)
        self._take_profit_price = price * (1.0 + tp_frac)

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-vrsi-linreg-hma-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-vrsi-linreg-hma-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.htf_bar_type)

    def on_reset(self) -> None:
        self._htf_closes.clear()
        self._htf_b_history.clear()
        self._vrsi_cum = 0.0
        self._prev_htf_close = None
        self._vrsi_history.clear()
        self._prev_vrsi = 0.0
        self._prev_pp = 0.0
        self._ema_d = None
        self._prev_zx = 0.0
        self._signal_closes.clear()
        self._prev_linreg = None
        self._prev_b = None
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
