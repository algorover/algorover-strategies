from __future__ import annotations

import math
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class LeveragedMartingaleReinforceLongConfig(StrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    take_profit_pct: PositiveFloat = 2.0
    position_multiplier: PositiveFloat = 2.0
    max_orders: PositiveInt = 10
    drop_pct: PositiveFloat = 1.0
    leverage: PositiveFloat = 5.0
    taker_fee_pct: PositiveFloat = 0.1
    enter_at_current_price: bool = True
    trade_size_usd: PositiveFloat = 1000.0
    warmup_days: PositiveInt = 30


class LeveragedMartingaleReinforceLong(Strategy):
    """Long-only leveraged martingale adds on drawdown with average take-profit.

    FMZ index 4770 (杠杆化马丁格尔期货交易策略Leveraged-Martingale-Futures-Trading-Strategy.md).
    Executable Pine opens the first long immediately when ``enterAtCurrentPrice`` is true,
    then adds when ``close`` falls ``dropPct`` below ``last_entry_price`` with size scaled
    by ``positionMultiplier^num_trades``. Take-profit is
    ``avg * (1 + takeProfitPct / leverage)`` plus a per-unit fee cushion. Pine fixed
    ``tradeSizeUSD`` sizing is mapped to fixed ``trade_size_usd`` per Pine leg, scaled by
    ``leverage * positionMultiplier^order_index``.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Changelog 2026-08-20: keep ``last_entry_price`` after take-profit like Pine ``var``.
    Changelog 2026-08-20: fixed USD leg sizing (Pine ``tradeSizeUSD``), not balance fraction.
    """

    def __init__(self, config: LeveragedMartingaleReinforceLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._last_entry_price: float | None = None
        self._avg_entry_price: float | None = None
        self._total_position_size = 0.0
        self._num_trades = 0
        self._started = False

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
        if not self._advance(bar, trade=True):
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id

        if self._num_trades > 0 and self._avg_entry_price is not None and self._total_position_size > 0.0:
            tp = self._avg_entry_price * (
                1.0 + float(self.config.take_profit_pct) / 100.0 / float(self.config.leverage)
            )
            fee_per_unit = close * float(self.config.taker_fee_pct) / 100.0
            if close > tp + fee_per_unit:
                self.close_all_positions(trade_id, reduce_only=True)
                self._reset_cycle()
                return

        if self._has_pending():
            return

        drop_threshold = float(self.config.drop_pct) / 100.0
        if self._num_trades == 0:
            if self.config.enter_at_current_price or (
                self._last_entry_price is not None
                and close < self._last_entry_price * (1.0 - drop_threshold)
            ):
                self._open_leg(close, order_index=0)
                self._started = True
        elif (
            self._last_entry_price is not None
            and close < self._last_entry_price * (1.0 - drop_threshold)
            and self._num_trades < int(self.config.max_orders)
        ):
            self._open_leg(close, order_index=self._num_trades)

    def _open_leg(self, close: float, *, order_index: int) -> None:
        usd_notional = (
            float(self.config.trade_size_usd)
            * float(self.config.leverage)
            * math.pow(float(self.config.position_multiplier), order_index)
        )
        quantity = self._qty_from_usd(close, usd_notional)
        if quantity is None:
            return
        qty = float(quantity)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        if self._avg_entry_price is None or self._total_position_size <= 0.0:
            self._avg_entry_price = close
            self._total_position_size = qty
        else:
            self._avg_entry_price = (
                (self._avg_entry_price * self._total_position_size) + (close * qty)
            ) / (self._total_position_size + qty)
            self._total_position_size += qty
        self._last_entry_price = close
        self._num_trades += 1

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        return trade

    def _reset_cycle(self) -> None:
        self._avg_entry_price = None
        self._total_position_size = 0.0
        self._num_trades = 0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty_from_usd(self, price: float, usd_notional: float):
        assert self.instrument is not None
        raw = usd_notional / (price * float(self.instrument.multiplier))
        try:
            return self.instrument.make_qty(raw, round_down=True)
        except ValueError:
            return None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._reset_cycle()
        self._started = False
