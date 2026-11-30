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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _highestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    max_val = max(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == max_val:
            return offset - (len(window) - 1)
    return 0


def _lowestbars(values: deque[float], length: int) -> int:
    window = list(values)[-length:]
    min_val = min(window)
    for offset in range(len(window) - 1, -1, -1):
        if window[offset] == min_val:
            return offset - (len(window) - 1)
    return 0


def _aroon_line(values: deque[float], period: int, *, highest: bool, scale: float) -> float | None:
    lookback = period + 1
    if len(values) < lookback:
        return None
    bars = _highestbars(values, lookback) if highest else _lowestbars(values, lookback)
    return scale * (bars + period) / period


class Aroon200StanceCloseLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 7
    aroon_scale: PositiveFloat = 200.0
    allow_long: bool = True
    allow_short: bool = False
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 24
    warmup_days: PositiveInt = 30


class Aroon200StanceCloseLong(Strategy):
    """Aroon upper/lower stance with same-bar ``close_all``.

    FMZ index 3684 (Aroon-Indicator-Based-Quantitative-Strategy.md). Pine uses
    ``200 * (highestbars/lowestbars + length) / length`` (not the usual 100
    scale). ``up = upper > lower`` arms long; ``dn = upper < lower`` arms short;
    every bar ends with ``strategy.close_all()``. Default ``needlong=true``,
    ``needshort=false``. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: Aroon200StanceCloseLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        maxlen = int(config.length) + 5
        self._highs: deque[float] = deque(maxlen=maxlen)
        self._lows: deque[float] = deque(maxlen=maxlen)
        self._entry_price = 0.0
        self._hold_bars = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar)
        if signals is None or self._has_pending():
            return
        up, dn = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._flatten_if_risk_exit(close, is_long=is_long, is_short=is_short):
            return
        if up and self.config.allow_long:
            self._enter(OrderSide.BUY, close)
        elif dn and self.config.allow_short:
            self._enter(OrderSide.SELL, close)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> tuple[bool, bool] | None:
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        period = int(self.config.length)
        scale = float(self.config.aroon_scale)
        upper = _aroon_line(self._highs, period, highest=True, scale=scale)
        lower = _aroon_line(self._lows, period, highest=False, scale=scale)
        if upper is None or lower is None:
            return None
        return upper > lower, upper < lower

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
            self._clear_risk_state()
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
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=current_equity, current_gross_exposure=current_gross_exposure, reserved_open_order_exposure=reserved_open_order_exposure)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="aroon-200-stance-close-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="aroon-200-stance-close-long", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "actual_notional": minimums.actual_notional, "quantity": quantity.as_double()})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._clear_risk_state()
