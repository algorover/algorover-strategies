from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


class ConnorsRsiDualMaLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 2
    rsi_entry_max: PositiveFloat = 10.0
    short_ma_length: PositiveInt = 5
    long_ma_length: PositiveInt = 200
    use_rsi_ma_filter: bool = True
    rsi_ma_length: PositiveInt = 4
    rsi_ma_entry_max: PositiveFloat = 30.0
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 220


class ConnorsRsiDualMaLong(Strategy):
    """Larry Connors-style RSI pullback long with dual SMA exit.

    FMZ index 3418 (Oscillation-Breakthrough-Strategy.md). Default Pine:
    ``RuleMRSI=true``, ``Rulestop=false`` — enter long when ``rsi(2) < 10``,
    ``close > sma(200)``, and ``sma(rsi,4) < 30``; ``strategy.close_all`` when
    ``close > sma(5)``. Long-only. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: ConnorsRsiDualMaLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        if config.short_ma_length >= config.long_ma_length:
            raise ValueError("short_ma_length must be less than long_ma_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._long_ma = SimpleMovingAverage(int(config.long_ma_length))
        self._short_ma = SimpleMovingAverage(int(config.short_ma_length))
        self._rsi_ma = SimpleMovingAverage(int(config.rsi_ma_length))
        self._exit_pending = False
        self._sizing_blocked = False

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
        ready = self._advance(bar, trade=True)
        if not ready and not self._exit_pending:
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if ready and is_long and close > float(self._short_ma.value):
            self._exit_pending = True
        pending = self._pending_orders()
        if self._exit_pending:
            for order in pending:
                if not order.is_reduce_only and not order.is_pending_cancel:
                    self.cancel_order(order)
            if not is_long and not pending:
                self._exit_pending = False
                return
            if is_long and not pending:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if is_long or pending or not ready:
            return

        entry_ok = float(self._rsi.value) < float(self.config.rsi_entry_max) and close > float(self._long_ma.value)
        if self.config.use_rsi_ma_filter:
            if not self._rsi_ma.initialized:
                return
            entry_ok = entry_ok and float(self._rsi_ma.value) < float(self.config.rsi_ma_entry_max)
        if not entry_ok:
            self._sizing_blocked = False
        elif not self._sizing_blocked and not self._enter(OrderSide.BUY, close):
            self._sizing_blocked = True

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._long_ma.update_raw(close)
        self._short_ma.update_raw(close)
        self._rsi.update_raw(close)
        if self._rsi.initialized:
            self._rsi_ma.update_raw(float(self._rsi.value))
        return (
            self._rsi.initialized
            and self._long_ma.initialized
            and self._short_ma.initialized
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
        """按当前权益和实际未平仓、未成交开仓预留计算 V3 开仓量。"""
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
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="connors-rsi-dual-ma-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="connors-rsi-dual-ma-long", instrument_id=str(self.config.instrument_id),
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

    def on_reset(self) -> None:
        self._rsi.reset()
        self._long_ma.reset()
        self._short_ma.reset()
        self._rsi_ma.reset()
        self._exit_pending = False
        self._sizing_blocked = False
