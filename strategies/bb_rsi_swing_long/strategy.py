from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class _BollingerBands:
    def __init__(self, length: int, std_dev: float) -> None:
        self._values: deque[float] = deque(maxlen=length)
        self._std_dev = std_dev
        self.lower: float | None = None

    def update(self, close: float) -> None:
        self._values.append(close)
        if len(self._values) < self._values.maxlen:
            self.lower = None
            return
        basis = sum(self._values) / len(self._values)
        deviation = sqrt(sum((v - basis) ** 2 for v in self._values) / len(self._values))
        self.lower = basis - self._std_dev * deviation

    @property
    def initialized(self) -> bool:
        return self.lower is not None


class BbRsiSwingLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_oversold: float = 35.58
    rsi_exit: float = 69.0
    bb_length: PositiveInt = 20
    bb_std_dev: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 10.0
    stop_loss_pct: PositiveFloat = 25.0
    warmup_days: PositiveInt = 60


class BbRsiSwingLong(Strategy):
    """Long-only BB lower-band dip with RSI exit and percent brackets.

    FMZ index 3334 — Bullish-Swing-Trading-Strategy-Based-on-Bollinger-Bands-and-RSI.md.
    Enter long when ``close < lower BB`` and ``RSI < 35.58``; exit on ``RSI > 69`` or
    ``10%`` take-profit / ``25%`` stop from average entry. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Opening orders use managed capital-fraction sizing.
    """

    def __init__(self, config: BbRsiSwingLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._bb = _BollingerBands(int(config.bb_length), float(config.bb_std_dev))
        self._tp_price = 0.0
        self._sl_price = 0.0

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

        if is_long:
            if self._brackets_hit(high, low) or signals["exit_signal"]:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                return
            if signals["entry_signal"]:
                self._refresh_brackets_from_position()
            return

        if signals["entry_signal"]:
            self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._rsi.update_raw(close)
        self._bb.update(close)
        if not self._rsi.initialized or not self._bb.initialized:
            return None
        assert self._bb.lower is not None
        rsi_pct = float(self._rsi.value) * 100.0
        entry_signal = rsi_pct < float(self.config.rsi_oversold) and close < self._bb.lower
        exit_signal = rsi_pct > float(self.config.rsi_exit)
        if not trade:
            return None
        return {"entry_signal": entry_signal, "exit_signal": exit_signal}

    def _refresh_brackets_from_position(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        avg = float(positions[0].avg_px_open)
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = avg * (1.0 + tp)
        self._sl_price = avg * (1.0 - sl)

    def _brackets_hit(self, high: float, low: float) -> bool:
        if self._tp_price <= 0.0 or self._sl_price <= 0.0:
            return False
        return high >= self._tp_price or low <= self._sl_price

    def _clear_brackets(self) -> None:
        self._tp_price = 0.0
        self._sl_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        tp = float(self.config.take_profit_pct) / 100.0
        sl = float(self.config.stop_loss_pct) / 100.0
        self._tp_price = price * (1.0 + tp)
        self._sl_price = price * (1.0 - sl)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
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
                strategy_slug="bb-rsi-swing-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-swing-long",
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
        self._rsi.reset()
        self._bb = _BollingerBands(int(self.config.bb_length), float(self.config.bb_std_dev))
        self._clear_brackets()
