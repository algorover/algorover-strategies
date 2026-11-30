from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


class BbSmaTrendAlignLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ma_fast_length: PositiveInt = 34
    ma_slow_length: PositiveInt = 89
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbSmaTrendAlignLong(Strategy):
    """Bollinger basis above aligned SMAs trend long.

    FMZ index 4446 (布林带RSI多均线趋势策略-Bollinger-Bands-RSI-Multi-MA-Trend-Strategy.md).
    Executable Pine entry: ``basis > ma34 and ma34 > ma89``; exit via ``strategy.close``
    when ``basis < ma34``. RSI/MACD plots are omitted from entry logic. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbSmaTrendAlignLongConfig) -> None:
        super().__init__(config)
        if config.ma_fast_length >= config.ma_slow_length:
            raise ValueError("ma_fast_length must be less than ma_slow_length")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(self.config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._ma_fast = SimpleMovingAverage(int(config.ma_fast_length))
        self._ma_slow = SimpleMovingAverage(int(config.ma_slow_length))
        self._entry_price = 0.0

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
        buy, sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
        elif sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_price = 0.0
        elif is_long:
            self._refresh_entry_price_from_position()
            if (
                self._entry_price > 0.0
                and close
                <= self._entry_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0

    def _basis(self) -> float | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        return sum(window) / bb_len

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        basis = self._basis()
        if (
            basis is None
            or not self._ma_fast.initialized
            or not self._ma_slow.initialized
        ):
            return None
        ma_fast = float(self._ma_fast.value)
        ma_slow = float(self._ma_slow.value)
        buy = basis > ma_fast and ma_fast > ma_slow
        sell = basis < ma_fast
        if not trade:
            return None
        return buy, sell

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _refresh_entry_price_from_position(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            self._entry_price = float(positions[0].avg_px_open)

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._entry_price = price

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
                strategy_slug="bb-sma-trend-align-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-sma-trend-align-long",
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
        self._entry_price = 0.0
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ma_fast.reset()
        self._ma_slow.reset()
        self._entry_price = 0.0
