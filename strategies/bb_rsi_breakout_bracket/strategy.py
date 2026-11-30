from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt
from typing import Literal

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


TradeDirection = Literal["long", "short", "both"]


class _BollingerBands:
    def __init__(self, length: int, std_dev: float) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._std_dev = std_dev
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.upper = self.lower = None
            return
        basis = sum(self._values) / len(self._values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._values) / len(self._values))
        offset = self._std_dev * deviation
        self.upper = basis + offset
        self.lower = basis - offset

    @property
    def initialized(self) -> bool:
        return self.upper is not None and self.lower is not None


class BbRsiBreakoutBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_midline: float = 50.0
    stop_loss_pct: PositiveFloat = 2.0
    risk_reward_ratio: PositiveFloat = 2.0
    trade_direction: TradeDirection = "both"
    warmup_days: PositiveInt = 60


class BbRsiBreakoutBracket(Strategy):
    """BB band breakout with RSI midline filter and fixed risk-reward brackets.

    FMZ index 3335 — Multi-Dimensional-Dynamic-Breakout-Trading-System-Based-on-
    Bollinger-Bands-and-RSI.md. Long when ``close > upper BB`` and ``RSI > 50``;
    short when ``close < lower BB`` and ``RSI < 50``. Brackets use ``2%`` stop and
    ``2% × risk_reward_ratio`` take-profit from the signal-bar close. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``trade_direction`` default ``both``.
    """

    def __init__(self, config: BbRsiBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb = _BollingerBands(int(config.bb_length), float(config.bb_mult))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side: Literal["long", "short", "flat"] = "flat"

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._brackets_hit(high, low):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_long = is_short = False

        if signals["long_signal"] and self._allows_long():
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._open_bracket("long", close)
            else:
                self._set_bracket("long", close)
        elif signals["short_signal"] and self._allows_short():
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._open_bracket("short", close)
            else:
                self._set_bracket("short", close)
        elif is_long and signals["long_signal"]:
            self._set_bracket("long", close)
        elif is_short and signals["short_signal"]:
            self._set_bracket("short", close)

    def _allows_long(self) -> bool:
        return self.config.trade_direction in ("long", "both")

    def _allows_short(self) -> bool:
        return self.config.trade_direction in ("short", "both")

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._bb.update(close)
        self._rsi.update_raw(close)
        if not self._bb.initialized or not self._rsi.initialized:
            return None
        assert self._bb.upper is not None and self._bb.lower is not None
        rsi_pct = float(self._rsi.value) * 100.0
        mid = float(self.config.rsi_midline)
        long_signal = close > self._bb.upper and rsi_pct > mid
        short_signal = close < self._bb.lower and rsi_pct < mid
        if not trade:
            return None
        return {"long_signal": long_signal, "short_signal": short_signal}

    def _set_bracket(self, side: Literal["long", "short"], entry: float) -> None:
        stop_pct = float(self.config.stop_loss_pct) / 100.0
        tp_pct = stop_pct * float(self.config.risk_reward_ratio)
        self._entry_price = entry
        self._side = side
        if side == "long":
            self._sl_price = entry * (1.0 - stop_pct)
            self._tp_price = entry * (1.0 + tp_pct)
        else:
            self._sl_price = entry * (1.0 + stop_pct)
            self._tp_price = entry * (1.0 - tp_pct)

    def _open_bracket(self, side: Literal["long", "short"], entry: float) -> bool:
        quantity = self._qty(entry)
        if quantity is None:
            return False
        self._set_bracket(side, entry)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
                quantity=quantity,
            ),
        )
        return True

    def _brackets_hit(self, high: float, low: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        if self._side == "long":
            return high >= self._tp_price or low <= self._sl_price
        if self._side == "short":
            return low <= self._tp_price or high >= self._sl_price
        return False

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._sl_price = 0.0
        self._side = "flat"

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-rsi-breakout-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-breakout-bracket",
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
        self._bb = _BollingerBands(int(self.config.bb_length), float(self.config.bb_mult))
        self._rsi.reset()
        self._reset_brackets()
