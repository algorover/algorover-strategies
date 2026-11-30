from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageFactory, MovingAverageType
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


class ComboMultiMaBarProfitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    instrument_id: InstrumentId
    bar_type: BarType
    sma_period_01: PositiveInt = 3
    sma_period_02: PositiveInt = 8
    sma_period_03: PositiveInt = 10
    ema_period_01: PositiveInt = 5
    ema_period_02: PositiveInt = 3
    max_profit_closes: PositiveInt = 5
    max_bars: PositiveInt = 10
    warmup_days: PositiveInt = 30


class ComboMultiMaBarProfitLong(Strategy):
    """Combo multi-MA long with profit-bar and max-hold exits.

    FMZ index 3865 (Multi-MA-Pair-Trading-Strategy.md). Despite the title, executable
    Pine is long-only on one symbol: Entry01/Entry02 OR gate with SMA/EMA filters;
    exit when ``BarsSinceEntry-1 >= MaxBars`` or profitable-bar count reaches
    ``MaxProfitCloses``. No ``period`` in source — ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: ComboMultiMaBarProfitLongConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma01 = MovingAverageFactory.create(
            int(config.sma_period_01),
            MovingAverageType.SIMPLE,
        )
        self._sma02 = MovingAverageFactory.create(
            int(config.sma_period_02),
            MovingAverageType.SIMPLE,
        )
        self._sma03 = MovingAverageFactory.create(
            int(config.sma_period_03),
            MovingAverageType.SIMPLE,
        )
        self._ema01 = MovingAverageFactory.create(
            int(config.ema_period_01),
            MovingAverageType.EXPONENTIAL,
        )
        self._ema02 = MovingAverageFactory.create(
            int(config.ema_period_02),
            MovingAverageType.EXPONENTIAL,
        )
        self._prev_close: float | None = None
        self._prev_open: float | None = None
        self._prev_sma01: float | None = None
        self._prev_sma02: float | None = None
        self._prev_volume: float | None = None
        self._bars_since_entry = 0
        self._max_profit_count = 0
        self._entry_price: float | None = None
        self._exit_requested = False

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        entry_sig, exit_sig = self._advance(bar=bar, trade=True, is_long=is_long)
        if entry_sig is None:
            return

        close = bar.close.as_double()
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long and exit_sig:
            self._exit_requested = True
        pending = self._pending_orders()
        for order in pending:
            # 信号已消失、开始退出或出现反向仓位时，旧增仓委托不能继续成交。
            if not order.is_reduce_only and (self._exit_requested or not entry_sig or is_short):
                cancellable = order.is_open or order.is_inflight or order.is_active_local
                if cancellable and not order.is_pending_cancel:
                    self.cancel_order(order)
        if pending:
            return
        if self._exit_requested:
            if is_long:
                # 退出单被拒绝或取消后，下根 bar 按真实持仓重试。
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._reset_cycle()
            self._exit_requested = False
        if is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if entry_sig and not is_long:
            self._enter(close)

    def _advance(
        self,
        *,
        bar: Bar,
        trade: bool,
        is_long: bool = False,
    ) -> tuple[bool | None, bool]:
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        volume = bar.volume.as_double()

        self._sma01.update_raw(close)
        self._sma02.update_raw(close)
        self._sma03.update_raw(close)
        self._ema01.update_raw(close)
        self._ema02.update_raw(close)

        if not (
            self._sma01.initialized
            and self._sma02.initialized
            and self._sma03.initialized
            and self._ema01.initialized
            and self._ema02.initialized
        ):
            self._stash_prev(close, open_, volume)
            return None, False

        sma01 = float(self._sma01.value)
        sma02 = float(self._sma02.value)
        sma03 = float(self._sma03.value)
        ema01 = float(self._ema01.value)
        ema02 = float(self._ema02.value)

        entry_sig = False
        if (
            not is_long
            and self._prev_close is not None
            and self._prev_sma01 is not None
            and self._prev_sma02 is not None
            and self._prev_volume is not None
            and self._prev_open is not None
        ):
            ohlc = (open_ + bar.high.as_double() + bar.low.as_double() + close) / 4.0
            prev_min = min(self._prev_open, self._prev_close)
            prev_max = max(self._prev_open, self._prev_close)
            entry01 = (
                close < sma03
                and close <= sma01
                and self._prev_close > self._prev_sma01
                and open_ > ema01
                and sma02 < self._prev_sma02
            )
            entry02 = (
                close < ema02
                and open_ > ohlc
                and volume <= self._prev_volume
                and (close < prev_min or close > prev_max)
            )
            entry_sig = entry01 or entry02

        exit_sig = False
        if trade:
            if not is_long:
                self._bars_since_entry = 0
                self._max_profit_count = 0
            else:
                self._bars_since_entry += 1
                if (
                    self._entry_price is not None
                    and close > self._entry_price
                    and self._bars_since_entry > 1
                ):
                    self._max_profit_count += 1
                exit_sig = (
                    self._bars_since_entry - 1 >= int(self.config.max_bars)
                    or self._max_profit_count >= int(self.config.max_profit_closes)
                )

        self._stash_prev(close, open_, volume, sma01, sma02)
        return entry_sig, exit_sig

    def _stash_prev(
        self,
        close: float,
        open_: float,
        volume: float,
        sma01: float | None = None,
        sma02: float | None = None,
    ) -> None:
        self._prev_close = close
        self._prev_open = open_
        self._prev_volume = volume
        if sma01 is not None:
            self._prev_sma01 = sma01
        if sma02 is not None:
            self._prev_sma02 = sma02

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
        self._entry_price = price
        self._bars_since_entry = 0
        self._max_profit_count = 0

    def _reset_cycle(self) -> None:
        self._entry_price = None
        self._bars_since_entry = 0
        self._max_profit_count = 0

    def _pending_orders(self) -> list:
        """合并开放与在途委托；原始订单对象只处理一次。"""
        trade_id = self.config.instrument_id
        orders = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*orders, *inflight)}.values())

    def _qty(self, price: float):
        """按当前权益与已占用/预留敞口计算受管开仓数量。"""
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
        except RuntimeError:
            # 快照不可用时禁止增仓；reduce-only 平仓独立执行。
            return None
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="combo-multi-ma-bar-profit-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-multi-ma-bar-profit-long", instrument_id=str(self.config.instrument_id),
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
        self._exit_requested = False
        self._sma01.reset()
        self._sma02.reset()
        self._sma03.reset()
        self._ema01.reset()
        self._ema02.reset()
        self._prev_close = None
        self._prev_open = None
        self._prev_sma01 = None
        self._prev_sma02 = None
        self._prev_volume = None
        self._reset_cycle()
