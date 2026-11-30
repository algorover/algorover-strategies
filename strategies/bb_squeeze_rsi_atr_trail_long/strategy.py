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


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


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

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class _WilderRsi:
    """Pine-compatible RSI on 0-100 scale."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._pending: list[float] = []

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.value is None:
            self._pending.append((gain, loss))
            if len(self._pending) < self._length:
                return None
            avg_gain = sum(g for g, _ in self._pending) / self._length
            avg_loss = sum(loss for _, loss in self._pending) / self._length
            self._avg_gain = avg_gain
            self._avg_loss = avg_loss
        else:
            self._avg_gain = ((self._length - 1) * self._avg_gain + gain) / self._length
            self._avg_loss = ((self._length - 1) * self._avg_loss + loss) / self._length
        if self._avg_loss == 0.0:
            self.value = 100.0
        else:
            rs = self._avg_gain / self._avg_loss
            self.value = 100.0 - (100.0 / (1.0 + rs))
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = 0.0
        self._avg_loss = 0.0
        self._pending.clear()


class BbSqueezeRsiAtrTrailLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_fast_length: PositiveInt = 10
    rsi_slow_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    warmup_days: PositiveInt = 30


class BbSqueezeRsiAtrTrailLong(Strategy):
    """BB squeeze with rising RSI and ATR trailing stop — long only.

    FMZ index 4671 (收缩带Bollinger与RSI组合策略Bollinger-Bands-and-RSI-Combination-Strategy.md).
    Enter when ``ATR*2 > 2*stdev`` squeeze, ATR average non-increasing, and both
    RSI(10)/RSI(14) rising; exit on ratcheting ``low - ATR*2`` trail or RSI
    overbought (14>70 and 10>14). Hand-rolled Wilder RSI on 0-100 scale.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbSqueezeRsiAtrTrailLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._atr = _WilderAtr(int(config.bb_length))
        self._prev_atr_x2: float | None = None
        self._rsi_fast = _WilderRsi(int(config.rsi_fast_length))
        self._rsi_slow = _WilderRsi(int(config.rsi_slow_length))
        self._prev_rsi_fast: float | None = None
        self._prev_rsi_slow: float | None = None
        self._entry_price: float | None = None
        self._stop_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        low = bar.low.as_double()

        if is_long and self._entry_price is not None and self._stop_price is not None:
            exit_sig = False
            if close <= self._entry_price and low <= self._stop_price:
                exit_sig = True
            elif close > self._entry_price and low <= self._stop_price:
                exit_sig = True
            elif state["overbought"]:
                exit_sig = True
            if exit_sig:
                self.close_all_positions(trade_id, reduce_only=True)
                self._entry_price = None
                self._stop_price = None
                is_long = False

        if state["enter"] and not is_long:
            self._enter(close, float(state["stop_seed"]))

        if not is_long and self._entry_price is not None and not state["squeezing"]:
            self._entry_price = None
            self._stop_price = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        atr_val = self._atr.update(high, low, close)
        rsi_fast = self._rsi_fast.update(close)
        rsi_slow = self._rsi_slow.update(close)
        if atr_val is None or rsi_fast is None or rsi_slow is None:
            return None

        stdev = _pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None:
            return None

        atr_x2 = atr_val * 2.0
        volat_decr = self._prev_atr_x2 is not None and atr_x2 <= self._prev_atr_x2

        boll_half_width = float(self.config.bb_mult) * stdev
        squeezing = atr_x2 > boll_half_width
        rsi_upslope = (
            self._prev_rsi_fast is not None
            and self._prev_rsi_slow is not None
            and rsi_fast > self._prev_rsi_fast
            and rsi_slow > self._prev_rsi_slow
        )
        overbought = rsi_slow > float(self.config.rsi_overbought) and rsi_fast > rsi_slow

        stop_seed = low - atr_x2
        if trade and self._stop_price is not None and self.portfolio.is_net_long(self.config.instrument_id):
            self._stop_price = max(self._stop_price, stop_seed)

        enter = False
        if trade and volat_decr and rsi_upslope and squeezing:
            enter = True

        self._prev_atr_x2 = atr_x2
        self._prev_rsi_fast = rsi_fast
        self._prev_rsi_slow = rsi_slow
        return {
            "enter": enter,
            "overbought": overbought,
            "squeezing": squeezing,
            "stop_seed": stop_seed,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float, stop_seed: float) -> bool:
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
                strategy_slug="bb-squeeze-rsi-atr-trail-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_price = price
        self._stop_price = stop_seed
        emit_order_sizing_approved(
            strategy_slug="bb-squeeze-rsi-atr-trail-long",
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
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._atr.reset()
        self._prev_atr_x2 = None
        self._rsi_fast.reset()
        self._rsi_slow.reset()
        self._prev_rsi_fast = None
        self._prev_rsi_slow = None
        self._entry_price = None
        self._stop_price = None
