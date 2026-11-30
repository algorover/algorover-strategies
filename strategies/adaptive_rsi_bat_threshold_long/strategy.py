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
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        delta = close - self._prev_close
        self._prev_close = close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            return None
        self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
        self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def seed(self, closes: list[float]) -> None:
        if len(closes) < self.period + 1:
            return
        gains = 0.0
        losses = 0.0
        for idx in range(1, self.period + 1):
            delta = closes[idx] - closes[idx - 1]
            gains += max(delta, 0.0)
            losses += max(-delta, 0.0)
        self._avg_gain = gains / self.period
        self._avg_loss = losses / self.period
        self._prev_close = closes[self.period]
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))


def _pine_stdev(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    items = list(values)
    mean = sum(items) / len(items)
    variance = sum((x - mean) ** 2 for x in items) / len(items)
    return variance**0.5


def _pine_linreg(values: deque[float]) -> float | None:
    if len(values) < 2:
        return None
    items = list(values)
    length = len(items)
    sum_x = sum(range(length))
    sum_y = sum(items)
    sum_xy = sum(i * y for i, y in enumerate(items))
    sum_x2 = sum(i * i for i in range(length))
    denom = length * sum_x2 - sum_x * sum_x
    if denom == 0.0:
        return items[-1]
    slope = (length * sum_xy - sum_x * sum_y) / denom
    intercept = (sum_y - slope * sum_x) / length
    return intercept + slope * (length - 1)


def bat_factor(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    window = deque(list(closes)[-length:], maxlen=length)
    sd = _pine_stdev(window)
    lr = _pine_linreg(window)
    if sd is None or lr is None or sd == 0.0:
        return 0.0
    lag_close = list(closes)[-(length + 1)]
    slope = (lr - lag_close) / (length + 1)
    ratio = slope / sd
    return max(-0.5, min(0.5, ratio))


class AdaptiveRsiBatThresholdLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    buy_level: PositiveFloat = 14.0
    adaptive_length: PositiveInt = 8
    adaptive_coefficient: PositiveFloat = 6.0
    exit_bars: PositiveInt = 28
    dollar_stop_loss: float = -1600.0
    order_fraction: PositiveFloat
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 120


class AdaptiveRsiBatThresholdLong(Strategy):
    """Bufi adaptive RSI threshold long with bar and dollar exits.

    FMZ index 5215 (Adaptive-RSI-Oscillator-Dynamic-Trading-Strategy-with-Threshold-Optimization.md).
    Pine BAT mode: ``osc < buyLevel * adapK * BAT(close, adapLen)`` opens long;
    fixed-bar and dollar stop-loss close. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Wilder RSI on 0–100 scale.
    """

    def __init__(self, config: AdaptiveRsiBatThresholdLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        maxlen = max(int(config.adaptive_length) + 5, int(config.rsi_length) + 10)
        self._closes: deque[float] = deque(maxlen=maxlen)
        self._bars_in_trade = 0
        self._entry_price: float | None = None
        self._entry_qty = 0.0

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
        if self._has_pending():
            self._advance(bar, trade=False)
            return

        long_sig = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._bars_in_trade += 1
            if self._should_exit(bar.close.as_double()):
                self._flatten()
                return
        if long_sig and not is_long:
            self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._closes.append(close)
        if self._rsi.value is None and len(self._closes) >= int(self.config.rsi_length) + 1:
            self._rsi.seed(list(self._closes))
        else:
            self._rsi.update(close)
        if self._rsi.value is None:
            return False
        factor = bat_factor(self._closes, int(self.config.adaptive_length))
        if factor is None or not trade:
            return False
        threshold = float(self.config.buy_level) * float(self.config.adaptive_coefficient) * factor
        return float(self._rsi.value) < threshold

    def _should_exit(self, close: float) -> bool:
        if (
            int(self.config.exit_bars) > 0
            and self._bars_in_trade >= int(self.config.exit_bars)
        ):
            return True
        if float(self.config.dollar_stop_loss) >= 0.0:
            return False
        if self._entry_price is None or self._entry_qty <= 0.0:
            return False
        open_profit = (close - self._entry_price) * self._entry_qty * float(
            self.instrument.multiplier if self.instrument else 1.0
        )
        return open_profit <= float(self.config.dollar_stop_loss)

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._bars_in_trade = 0
        self._entry_price = None
        self._entry_qty = 0.0

    def on_order_filled(self, event) -> None:
        if event.order_side != OrderSide.BUY:
            return
        fill_qty = event.last_qty.as_double()
        fill_px = event.last_px.as_double()
        total = self._entry_qty + fill_qty
        if total <= 0.0:
            return
        prior = (self._entry_price or 0.0) * self._entry_qty
        self._entry_price = (prior + fill_px * fill_qty) / total
        self._entry_qty = total
        self._bars_in_trade = 0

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

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-rsi-bat-threshold-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        except ValueError:
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-rsi-bat-threshold-long",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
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
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._bars_in_trade = 0
        self._entry_price = None
        self._entry_qty = 0.0
