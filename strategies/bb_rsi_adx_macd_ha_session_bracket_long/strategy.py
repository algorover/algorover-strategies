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


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        return sum(self._values) / self.period


class _Ema:
    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self.period = period
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._prev_close: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.value is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.period:
                self._prev_close = close
                return None
            self._avg_gain = sum(self._seed_gains) / self.period
            self._avg_loss = sum(self._seed_losses) / self.period
        else:
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
        self._prev_close = close
        if self._avg_loss == 0.0:
            self.value = 100.0
        elif self._avg_gain == 0.0:
            self.value = 0.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - 100.0 / (1.0 + rs)
        return self.value


class _SourceAdx:
    """Pine custom ADX: SMA of DX with shared smoothed TR/DM accumulators."""

    def __init__(self, length: int) -> None:
        self.length = length
        self._smoothed_tr = 0.0
        self._smoothed_plus = 0.0
        self._smoothed_minus = 0.0
        self._dx_window: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        prev_close = close if self._prev_close is None else self._prev_close
        prev_high = high if self._prev_high is None else self._prev_high
        prev_low = low if self._prev_low is None else self._prev_low
        true_range = max(high - low, abs(high - prev_close), abs(low - prev_close))
        plus_dm = max(high - prev_high, 0.0) if high - prev_high > prev_low - low else 0.0
        minus_dm = max(prev_low - low, 0.0) if prev_low - low > high - prev_high else 0.0
        self._smoothed_tr += true_range - self._smoothed_tr / self.length
        self._smoothed_plus += plus_dm - self._smoothed_plus / self.length
        self._smoothed_minus += minus_dm - self._smoothed_minus / self.length
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if self._smoothed_tr <= 0.0:
            return None
        di_plus = self._smoothed_plus / self._smoothed_tr * 100.0
        di_minus = self._smoothed_minus / self._smoothed_tr * 100.0
        total = di_plus + di_minus
        dx = abs(di_plus - di_minus) / (total if total else 1.0) * 100.0
        self._dx_window.append(dx)
        if len(self._dx_window) < self.length:
            return None
        self.value = sum(self._dx_window) / self.length
        return self.value


class _HeikinAshi:
    def __init__(self) -> None:
        self.ha_open = 0.0
        self.ha_close = 0.0
        self._initialized = False

    def update(self, open_: float, high: float, low: float, close: float) -> tuple[float, float]:
        ha_close = (open_ + high + low + close) / 4.0
        if not self._initialized:
            ha_open = (open_ + close) / 2.0
            self._initialized = True
        else:
            ha_open = (self.ha_open + self.ha_close) / 2.0
        self.ha_open = ha_open
        self.ha_close = ha_close
        next_ha_open = (ha_open + ha_close) / 2.0
        return ha_close, next_ha_open


class BbRsiAdxMacdHaSessionBracketLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 15
    bb_mult: PositiveFloat = 4.989
    rsi_length: PositiveInt = 80
    rsi_comparator: PositiveFloat = 39.2
    adx_length: PositiveInt = 70
    adx_comparator: PositiveFloat = 14.0
    macd_fast: PositiveInt = 60
    macd_slow: PositiveInt = 100
    macd_signal: PositiveInt = 75
    min_target_pct: PositiveFloat = 0.75
    stop_low_pct: PositiveFloat = 0.22
    stop_close_pct: PositiveFloat = 0.32
    warmup_days: PositiveInt = 90


class BbRsiAdxMacdHaSessionBracketLong(Strategy):
    """BB touch, RSI, custom ADX, Heikin-Ashi and MACD long with percent brackets.

    FMZ index 5587 (Quantitative-Trend-Tracking-Strategy.md). Pine long when
    ``low < lower BB``, ``rsi > comparator``, ``adx > comparator``, ``close > nextHaOpen``,
    ``macd > signal``; ``strategy.exit`` bracket from stop/target tick math. Source
    ``period: 5h`` unsupported → ``1-HOUR-LAST-EXTERNAL``; bar lengths scaled ×5.
    Stock session filter omitted on 24/7 perpetual futures.
    """

    def __init__(self, config: BbRsiAdxMacdHaSessionBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb_values: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._adx = _SourceAdx(int(config.adx_length))
        self._macd_fast = _Ema(int(config.macd_fast))
        self._macd_slow = _Ema(int(config.macd_slow))
        self._macd_signal = _Sma(int(config.macd_signal))
        self._ha = _HeikinAshi()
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
        entry = self._advance(bar, trade=True)
        if self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._refresh_brackets(close, high, low)
            if self._bracket_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                is_long = False
        if entry and not is_long:
            if self._enter(OrderSide.BUY, close):
                self._set_brackets(close, high, low)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._bb_values.append(high)
        if len(self._bb_values) < int(self.config.bb_length):
            return False
        basis = sum(self._bb_values) / len(self._bb_values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._bb_values) / len(self._bb_values))
        upper = basis + float(self.config.bb_mult) * deviation
        lower = basis - float(self.config.bb_mult) * deviation

        rsi = self._rsi.update(close)
        adx = self._adx.update(high, low, close)
        _, next_ha_open = self._ha.update(open_, high, low, close)
        fast = self._macd_fast.update(high)
        slow = self._macd_slow.update(high)
        macd = fast - slow
        signal = self._macd_signal.update(macd)

        if rsi is None or adx is None or signal is None:
            return False

        return (
            low < lower
            and rsi > float(self.config.rsi_comparator)
            and adx > float(self.config.adx_comparator)
            and close > next_ha_open
            and macd > signal
        )

    def _set_brackets(self, close: float, high: float, low: float) -> None:
        stop_candidate_low = low - low * float(self.config.stop_low_pct) / 100.0
        stop_candidate_close = close - close * float(self.config.stop_close_pct) / 100.0
        self._stop_price = max(stop_candidate_low, stop_candidate_close)
        target_candidate = close + close * float(self.config.min_target_pct) / 100.0
        basis = sum(self._bb_values) / len(self._bb_values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._bb_values) / len(self._bb_values))
        upper = basis + float(self.config.bb_mult) * deviation
        self._take_profit_price = max(upper, target_candidate)

    def _refresh_brackets(self, close: float, high: float, low: float) -> None:
        if self._stop_price <= 0.0:
            self._set_brackets(close, high, low)

    def _bracket_hit(self, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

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
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            return True
        return False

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
                strategy_slug="bb-rsi-adx-macd-ha-session-bracket-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-adx-macd-ha-session-bracket-long",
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bb_values.clear()
        self._rsi = _WilderRsi(int(self.config.rsi_length))
        self._adx = _SourceAdx(int(self.config.adx_length))
        self._macd_fast = _Ema(int(self.config.macd_fast))
        self._macd_slow = _Ema(int(self.config.macd_slow))
        self._macd_signal = _Sma(int(self.config.macd_signal))
        self._ha = _HeikinAshi()
        self._clear_brackets()
