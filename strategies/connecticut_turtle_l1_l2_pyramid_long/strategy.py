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
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)


def rma_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class ConnecticutTurtleL1L2PyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    stop_atr_multiplier: PositiveFloat = 2.0
    pyramid_atr_multiplier: PositiveFloat = 1.0
    l1_long: PositiveInt = 20
    l2_long: PositiveInt = 55
    l1_long_exit: PositiveInt = 10
    l2_long_exit: PositiveInt = 20
    max_total_buys: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 0.60
    max_equivalent_leverage: PositiveFloat = 10.0
    pyramid_leg_fraction: PositiveFloat = 0.06
    warmup_days: PositiveInt = 90


class ConnecticutTurtleL1L2PyramidLong(Strategy):
    """Long-only Connecticut Turtle L1/L2 close breakout with ATR pyramid.

    FMZ index 4552 (康乃狄克海龟系统Connecticut-Turtle-System.md). Executable Pine:
    enter long when ``close > highest(55)[1]`` (L2, always) else ``close > highest(20)[1]``
    (L1, skipped after a winning channel exit); pyramid while ``close > nextBuyPrice``
    up to 6 fills; exit on ATR stop (2×) or ``close < lowest(10)[1] or lowest(20)[1]``.
    ADX/DI is computed in source but ``filter = true`` (unused). Source ``period: 1d``
    → ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` / ``pyramid_leg_fraction`` replace
    10% equity per fill. Pine ``totalPrice := totalPrice + buyPrice`` keeps avg at the
    first fill price; win/loss uses that avg.
    """

    def __init__(self, config: ConnecticutTurtleL1L2PyramidLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction < config.pyramid_leg_fraction:
            raise ValueError("pyramid leg fraction exceeds the public base order fraction")
        extra = int(config.max_total_buys) - 1
        total = float(config.order_fraction) + float(config.pyramid_leg_fraction) * max(extra, 0)
        if total > float(config.max_total_exposure_fraction):
            raise ValueError("initial and pyramid legs exceed the measured envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        max_len = max(
            config.l1_long,
            config.l2_long,
            config.l1_long_exit,
            config.l2_long_exit,
            config.atr_period,
        )
        self._highs: deque[float] = deque(maxlen=max_len)
        self._lows: deque[float] = deque(maxlen=max_len)
        self._prev_close: float | None = None
        self._atr: float | None = None
        self._atr_seed: list[float] = []
        self._win = False
        self._mode = ""
        self._buy_price = 0.0
        self._avg_price = 0.0
        self._total_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._total_buys = 0
        self._in_buy = False
        self._pending_initial = False
        self._pending_add: tuple[float, float, float, float, float] | None = None
        self._last_position_qty = 0.0
        self._exit_pending = False
        self._exit_win = False
        self._restart_l2: tuple[float, float, float] | None = None
        self._blocked_entry = False
        self._blocked_add = False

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
        levels = self._advance(bar, trade=False)
        if levels is None:
            return
        high = bar.high.as_double()
        close = bar.close.as_double()
        atr = levels["atr"]
        self._sync_fills()
        if self._exit_pending:
            self._finish_exit()
            return
        pending = self._pending_orders()
        if self._pending_initial:
            if close < self._vol_stop_price:
                self._exit_pending = True
                self._exit_win = False
                self._finish_exit()
                return
            if not pending and not self.portfolio.is_net_long(self.config.instrument_id):
                if not self._submit(float(self.config.order_fraction), close):
                    self._clear_buy(win=False)
                    self._blocked_entry = True
            return
        if not self._in_buy:
            if pending or self.portfolio.is_net_long(self.config.instrument_id):
                return
            if close <= levels["l1_long_prev"] and close <= levels["l2_long_prev"]:
                self._blocked_entry = False
            if self._blocked_entry:
                return
            if close > levels["l2_long_prev"]:
                self._start_buy("L2", close, high, atr)
            elif close > levels["l1_long_prev"] and not self._win:
                self._start_buy("L1", close, high, atr)
            return
        if not self.portfolio.is_net_long(self.config.instrument_id):
            if not pending:
                self._clear_buy(win=False)
            return
        if close < self._vol_stop_price:
            self._exit_pending = True
            self._exit_win = False
            self._finish_exit()
            return
        if self._mode == "L1" and close > levels["l2_long_prev"] and self._win:
            # 保留原 L1→L2 切换条件；必须等旧仓真实平掉后再开 L2。
            self._restart_l2 = (close, close, atr)
            self._exit_pending = True
            self._exit_win = False
            self._finish_exit()
            return
        if close < levels["l1_exit_prev"] or close < levels["l2_exit_prev"]:
            self._exit_pending = True
            self._exit_win = close >= self._avg_price
            self._finish_exit()
            return
        if self._pending_add is not None:
            # 已提交的腿只等委托终态/实际成交，不在连续 bar 上重复提交。
            return
        if close <= self._next_buy_price:
            self._blocked_add = False
        if close > self._next_buy_price and self._total_buys < int(self.config.max_total_buys):
            if not pending and not self._blocked_add:
                self._pyramid_buy(close, high, atr)

    def _position_qty(self) -> float:
        """只把实际成交后的当前持仓数量计入金字塔腿数。"""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return sum(float(position.quantity.as_double()) for position in positions)

    def _sync_fills(self) -> None:
        actual = self._position_qty()
        opening_pending = any(not order.is_reduce_only for order in self._pending_orders())
        # 部分成交在剩余委托终态前不推进腿数或最终保护价。
        if not opening_pending:
            if self._pending_initial and actual > 0.0:
                self._pending_initial = False
                self._total_buys = 1
            elif self._pending_add is not None and actual > self._pending_add[4]:
                _, close, high, atr, _ = self._pending_add
                self._record_pyramid(close, high, atr)
                self._pending_add = None
                self._blocked_add = False
            elif self._pending_add is not None:
                # 无成交的拒单/撤单已终态：丢弃旧腿，等新的价格突破再申请。
                self._pending_add = None
                self._blocked_add = True
        self._last_position_qty = actual

    def _finish_exit(self) -> None:
        """撤销未成交加仓并重复保护平仓，直到持仓和未完成订单均结束。"""
        pending = self._pending_orders()
        for order in pending:
            if not order.is_reduce_only and not order.is_pending_cancel:
                self.cancel_order(order)
        if self.portfolio.is_net_long(self.config.instrument_id):
            if not pending:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if pending:
            return
        restart = self._restart_l2
        self._restart_l2 = None
        self._clear_buy(win=self._exit_win)
        self._exit_pending = False
        if restart is not None:
            self._start_buy("L2", *restart)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_highs = list(self._highs)
        prev_lows = list(self._lows)
        if self._prev_close is not None:
            tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
            period = int(self.config.atr_period)
            if self._atr is None:
                self._atr_seed.append(tr)
                if len(self._atr_seed) >= period:
                    self._atr = sum(self._atr_seed) / period
            else:
                self._atr = rma_next(self._atr, tr, period)
        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)
        if self._atr is None:
            return None
        l1 = int(self.config.l1_long)
        l2 = int(self.config.l2_long)
        l1_e = int(self.config.l1_long_exit)
        l2_e = int(self.config.l2_long_exit)
        if len(prev_highs) < l2 or len(prev_lows) < l2_e:
            return None
        l1_long_prev = max(prev_highs[-l1:]) if len(prev_highs) >= l1 else None
        l2_long_prev = max(prev_highs[-l2:]) if len(prev_highs) >= l2 else None
        l1_exit_prev = min(prev_lows[-l1_e:]) if len(prev_lows) >= l1_e else None
        l2_exit_prev = min(prev_lows[-l2_e:]) if len(prev_lows) >= l2_e else None
        if None in (l1_long_prev, l2_long_prev, l1_exit_prev, l2_exit_prev):
            return None
        return {
            "atr": self._atr,
            "l1_long_prev": float(l1_long_prev),
            "l2_long_prev": float(l2_long_prev),
            "l1_exit_prev": float(l1_exit_prev),
            "l2_exit_prev": float(l2_exit_prev),
        }

    def _start_buy(self, mode: str, close: float, high: float, atr: float) -> None:
        self._mode = mode
        self._win = False
        self._buy_price = close
        self._total_buys = 0
        self._total_price = close
        self._avg_price = close
        self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * atr
        self._next_buy_price = high + float(self.config.pyramid_atr_multiplier) * atr
        self._in_buy = True
        self._pending_initial = True
        if not self._submit(float(self.config.order_fraction), close):
            self._clear_buy(win=False)
            self._blocked_entry = True

    def _record_pyramid(self, close: float, high: float, atr: float) -> None:
        self._vol_stop_price = close - float(self.config.stop_atr_multiplier) * atr
        self._next_buy_price = high + float(self.config.pyramid_atr_multiplier) * atr
        self._total_buys += 1
        self._total_price += self._buy_price
        self._avg_price = self._total_price / self._total_buys

    def _pyramid_buy(self, close: float, high: float, atr: float) -> None:
        filled_before_submit = self._position_qty()
        # 快照故障时尚未提交订单，不能把这次尝试记作待确认加仓。
        if self._submit(float(self.config.pyramid_leg_fraction), close):
            self._pending_add = (
                float(self.config.pyramid_leg_fraction), close, high, atr, filled_before_submit,
            )
        else:
            self._blocked_add = True

    def _clear_buy(self, *, win: bool) -> None:
        self._in_buy = False
        self._win = win
        self._buy_price = 0.0
        self._avg_price = 0.0
        self._total_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._total_buys = 0
        self._mode = ""
        self._pending_initial = False
        self._pending_add = None
        self._last_position_qty = 0.0

    def _has_pending(self) -> bool:
        return bool(self._pending_orders())

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _submit(self, fraction: float, price: float) -> bool:
        """只提交新腿；腿数和保护价由后续真实成交确认推进。"""
        quantity = self._qty(price, fraction)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )
            return True
        return False

    def _qty(self, price: float, fraction: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                strategy_size_multiplier=fraction / float(self.config.order_fraction),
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
                strategy_slug="connecticut-turtle-l1-l2-pyramid-long", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="connecticut-turtle-l1-l2-pyramid-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure,
                     "reserved_open_order_exposure": decision.reserved_open_order_exposure},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._prev_close = None
        self._atr = None
        self._atr_seed.clear()
        self._win = False
        self._mode = ""
        self._buy_price = 0.0
        self._avg_price = 0.0
        self._total_price = 0.0
        self._next_buy_price = 0.0
        self._vol_stop_price = 0.0
        self._total_buys = 0
        self._in_buy = False
        self._pending_initial = False
        self._pending_add = None
        self._last_position_qty = 0.0
        self._exit_pending = False
        self._exit_win = False
        self._restart_l2 = None
        self._blocked_entry = False
        self._blocked_add = False
