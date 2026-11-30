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


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._previous_close: float | None = None
        self._tr_sum = 0.0
        self._count = 0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._previous_close is not None:
            tr = max(tr, abs(high - self._previous_close), abs(low - self._previous_close))
        self._previous_close = close
        if self._count < self.period:
            self._tr_sum += tr
            self._count += 1
            if self._count == self.period:
                self.value = self._tr_sum / self.period
            return
        assert self.value is not None
        self.value = ((self.period - 1) * self.value + tr) / self.period

    def reset(self) -> None:
        self.value = None
        self._previous_close = None
        self._tr_sum = 0.0
        self._count = 0


class _AdaptiveTrendEngine:
    """Pine v2 adaptive BB/ATR trend channel with re-entry and loss-cut."""

    def __init__(
        self,
        *,
        atr_period: int,
        bandwidth: float,
        min_factor: float,
        max_factor: float,
        bb_period: int = 20,
        bb_mult: float = 2.0,
    ) -> None:
        self._atr = _WilderAtr(atr_period)
        self._bandwidth = bandwidth
        self._min_factor = min_factor
        self._max_factor = max_factor
        self._bb_period = bb_period
        self._bb_mult = bb_mult
        self._closes: deque[float] = deque(maxlen=bb_period)
        self._ema_basis: float | None = None
        self._trend_up: float | None = None
        self._trend_down: float | None = None
        self._trend = 1
        self._prev_trend = 1
        self._price_cut: float | None = None
        self._current_trend = 1
        self._has_position = False
        self._prev_close: float | None = None
        self._prev_sig_trend_long = False
        self._prev_sig_trend_short = False
        self._prev_sig_reentry_long = False
        self._prev_sig_reentry_short = False

    @property
    def initialized(self) -> bool:
        return self._atr.initialized and len(self._closes) == self._bb_period and self._ema_basis is not None

    def update(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> dict[str, bool] | None:
        self._closes.append(close)
        self._ema_basis = _ema_next(self._ema_basis, close, self._bb_period)
        self._atr.update(high, low, close)
        if not self.initialized or self._ema_basis is None or self._ema_basis == 0.0:
            self._prev_close = close
            return None

        values = list(self._closes)
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / len(values)
        dev = self._bb_mult * variance ** 0.5
        upper_bb = self._ema_basis + dev
        lower_bb = self._ema_basis - dev
        raw_factor = ((upper_bb - lower_bb) / self._ema_basis) * self._bandwidth
        factor = max(self._min_factor, min(raw_factor, self._max_factor))
        hl2 = (high + low) / 2.0
        up = hl2 - factor * float(self._atr.value)
        dn = hl2 + factor * float(self._atr.value)

        prev_trend_up = self._trend_up
        prev_trend_down = self._trend_down
        prev_close = self._prev_close if self._prev_close is not None else close

        if prev_trend_up is None:
            trend_up = up
        elif prev_close > prev_trend_up:
            trend_up = max(up, prev_trend_up)
        else:
            trend_up = up

        if prev_trend_down is None:
            trend_down = dn
        elif prev_close < prev_trend_down:
            trend_down = min(dn, prev_trend_down)
        else:
            trend_down = dn

        prev_trend = self._trend
        if prev_trend_down is not None and close > prev_trend_down:
            trend = 1
        elif prev_trend_up is not None and close < prev_trend_up:
            trend = -1
        else:
            trend = prev_trend if prev_trend != 0 else 1

        sig_trend_long = prev_trend == -1 and trend == 1
        sig_trend_short = prev_trend == 1 and trend == -1

        if (
            self._prev_sig_trend_long
            or self._prev_sig_trend_short
            or self._prev_sig_reentry_long
            or self._prev_sig_reentry_short
        ):
            price_cut = open_
        else:
            price_cut = self._price_cut if self._price_cut is not None else open_

        if self._prev_sig_trend_long:
            current_trend = 1
        elif self._prev_sig_trend_short:
            current_trend = -1
        else:
            current_trend = self._current_trend

        if sig_trend_long or sig_trend_short:
            sig_loss_cut = False
        elif current_trend == 1:
            sig_loss_cut = price_cut > low
        elif current_trend == -1:
            sig_loss_cut = price_cut < high
        else:
            sig_loss_cut = False

        if sig_loss_cut:
            has_position = False
        elif (
            self._prev_sig_trend_long
            or self._prev_sig_trend_short
            or self._prev_sig_reentry_long
            or self._prev_sig_reentry_short
        ):
            has_position = True
        else:
            has_position = self._has_position

        sig_reentry_long = not has_position and current_trend == 1 and low > price_cut
        sig_reentry_short = not has_position and current_trend == -1 and high < price_cut

        self._trend_up = trend_up
        self._trend_down = trend_down
        self._prev_trend = prev_trend
        self._trend = trend
        self._price_cut = price_cut
        self._current_trend = current_trend
        self._has_position = has_position
        self._prev_close = close
        self._prev_sig_trend_long = sig_trend_long
        self._prev_sig_trend_short = sig_trend_short
        self._prev_sig_reentry_long = sig_reentry_long
        self._prev_sig_reentry_short = sig_reentry_short

        return {
            "long": sig_trend_long or sig_reentry_long,
            "short": sig_trend_short or sig_reentry_short,
            "close_long": sig_loss_cut and current_trend == 1,
            "close_short": sig_loss_cut and current_trend == -1,
        }

    def reset(self) -> None:
        self._atr.reset()
        self._closes.clear()
        self._ema_basis = None
        self._trend_up = None
        self._trend_down = None
        self._trend = 1
        self._prev_trend = 1
        self._price_cut = None
        self._current_trend = 1
        self._has_position = False
        self._prev_close = None
        self._prev_sig_trend_long = False
        self._prev_sig_trend_short = False
        self._prev_sig_reentry_long = False
        self._prev_sig_reentry_short = False


class BbAtrAdaptiveTrendFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 2
    bandwidth: PositiveFloat = 50.0
    min_factor: PositiveFloat = 0.5
    max_factor: PositiveFloat = 3.0
    warmup_days: PositiveInt = 60


class BbAtrAdaptiveTrendFlip(Strategy):
    """BB-scaled ATR adaptive trend channel with re-entry and loss-cut exits.

    FMZ index 5271 (Adaptive-Trend-Following-Strategy.md). Pine builds EMA(20)
    Bollinger bandwidth factor, ATR-scaled trend rails, flips on trend changes,
    re-enters when price respects ``price_cut``, and closes on loss-cut breach.
    Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbAtrAdaptiveTrendFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._engine = _AdaptiveTrendEngine(
            atr_period=int(config.atr_period),
            bandwidth=float(config.bandwidth),
            min_factor=float(config.min_factor),
            max_factor=float(config.max_factor),
        )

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
        sig = self._advance(bar, trade=True)
        if sig is None:
            return

        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if is_long and sig["close_long"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = False
        if is_short and sig["close_short"]:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short = False

        if self._has_pending():
            return

        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if sig["long"]:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_long(trade_id):
                self._enter(OrderSide.BUY, close)
        if sig["short"]:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_short(trade_id):
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        result = self._engine.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not trade or result is None:
            return None
        return result

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                    self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double() if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-atr-adaptive-trend-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-atr-adaptive-trend-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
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

    def on_reset(self) -> None:
        self._engine.reset()
