from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def wma_last(values: deque[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = list(values)[-period:]
    weights = range(1, period + 1)
    return sum(w * v for w, v in zip(weights, window, strict=True)) / sum(weights)


class CmfDpoCoppockAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cmf_length: PositiveInt = 20
    dpo_length: PositiveInt = 21
    coppock_short_roc: PositiveInt = 11
    coppock_long_roc: PositiveInt = 14
    coppock_wma: PositiveInt = 10
    atr_length: PositiveInt = 14
    volatility_factor: PositiveFloat = 1.0
    atr_sl_mult: PositiveFloat = 2.0
    atr_tp_mult: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90


class CmfDpoCoppockAtrBracketFlip(Strategy):
    """CMF, DPO, and Coppock zero-line crossover with ATR brackets.

    FMZ index 3884 (Multi-Market-Adaptive-Multi-Indicator-Trend-Following-Strategy.md).
    Executable Pine (Crypto defaults): long when CMF>0, DPO>0, Coppock>0 and
    ``crossover(coppock, 0)``; short when all three negative and ``crossunder``.
    Brackets at entry bar ``close ± ATR * mult * volatility_factor`` (2R stop, 3R TP).
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces
  Pine percent-of-equity sizing; ``max_open_trades`` omitted (single-instrument netting).
    """

    def __init__(self, config: CmfDpoCoppockAtrBracketFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length))
        self._closes: deque[float] = deque()
        self._mf_volumes: deque[float] = deque(maxlen=int(config.cmf_length))
        self._volumes: deque[float] = deque(maxlen=int(config.cmf_length))
        self._roc_sum: deque[float] = deque(maxlen=int(config.coppock_wma))
        self._prev_coppock: float | None = None
        self._dpo_offset = math.floor(int(config.dpo_length) / 2) + 1
        self._long_stop: float | None = None
        self._long_tp: float | None = None
        self._short_stop: float | None = None
        self._short_tp: float | None = None
        self._pending_reversal: int | None = None
        self._sizing_rejected_side: int | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        exit_now = False
        if is_long:
            if self._long_stop is not None and low <= self._long_stop:
                exit_now = True
            elif self._long_tp is not None and high >= self._long_tp:
                exit_now = True
        elif is_short:
            if self._short_stop is not None and high >= self._short_stop:
                exit_now = True
            elif self._short_tp is not None and low <= self._short_tp:
                exit_now = True
        else:
            # 仅真实空仓确认后清理退出意图和旧方向 bracket。
            self._exit_requested = False
            self._clear_long_brackets()
            self._clear_short_brackets()

        long_sig, short_sig = self._advance(bar, trade=True)
        fresh_side = 1 if long_sig else -1 if short_sig else None
        # 确定性 sizing 拒绝等待信号消退或变向，退出单仍按真实持仓重试。
        if self._sizing_rejected_side is not None and fresh_side != self._sizing_rejected_side:
            self._sizing_rejected_side = None
        self._exit_requested = self._exit_requested or exit_now
        if self._exit_requested:
            if long_sig or short_sig:
                self._pending_reversal = 1 if long_sig else -1
        elif long_sig and is_short:
            self._pending_reversal = 1
        elif short_sig and is_long:
            self._pending_reversal = -1
        elif self._pending_reversal is not None:
            if (long_sig and self._pending_reversal == -1) or (short_sig and self._pending_reversal == 1):
                self._pending_reversal = 1 if long_sig else -1
        target = 0 if self._exit_requested and self._pending_reversal is None else self._pending_reversal
        if target is None:
            target = 1 if long_sig else -1 if short_sig else None
        if self._has_pending(target):
            return
        if self._exit_requested:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        vol = float(self.config.volatility_factor)
        atr_offset = float(self._atr.value) * vol
        if self._pending_reversal is not None:
            # 单根交叉信号保留到旧仓真实平仓；sizing 拒绝后清除目标。
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            side = OrderSide.BUY if self._pending_reversal == 1 else OrderSide.SELL
            if self._sizing_rejected_side == self._pending_reversal:
                self._pending_reversal = None
                return
            if self._enter(side, close):
                if self._pending_reversal == 1:
                    self._long_stop = close - atr_offset * float(self.config.atr_sl_mult)
                    self._long_tp = close + atr_offset * float(self.config.atr_tp_mult)
                    self._clear_short_brackets()
                else:
                    self._short_stop = close + atr_offset * float(self.config.atr_sl_mult)
                    self._short_tp = close - atr_offset * float(self.config.atr_tp_mult)
                    self._clear_long_brackets()
                self._pending_reversal = None
            elif self._sizing_rejected_side is not None:
                self._pending_reversal = None
            return
        if not long_sig and not short_sig:
            return

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal = 1
                return
            if self._sizing_rejected_side != 1 and self._enter(OrderSide.BUY, close):
                self._long_stop = close - atr_offset * float(self.config.atr_sl_mult)
                self._long_tp = close + atr_offset * float(self.config.atr_tp_mult)
                self._clear_short_brackets()
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._pending_reversal = -1
                return
            if self._sizing_rejected_side != -1 and self._enter(OrderSide.SELL, close):
                self._short_stop = close + atr_offset * float(self.config.atr_sl_mult)
                self._short_tp = close - atr_offset * float(self.config.atr_tp_mult)
                self._clear_long_brackets()

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._atr.update_raw(high, low, close)
        self._closes.append(close)

        if high != low:
            mf_mult = ((close - low) - (high - close)) / (high - low)
        else:
            mf_mult = 0.0
        self._mf_volumes.append(mf_mult * volume)
        self._volumes.append(volume)

        cmf = dpo = coppock = None
        if len(self._mf_volumes) >= int(self.config.cmf_length):
            vol_sum = sum(self._volumes)
            cmf = sum(self._mf_volumes) / vol_sum if vol_sum > 0.0 else 0.0

        need_dpo = int(self.config.dpo_length) + self._dpo_offset
        if len(self._closes) >= need_dpo:
            lagged = list(self._closes)[-(self._dpo_offset + int(self.config.dpo_length)) : -self._dpo_offset]
            lagged_sma = sum(lagged) / len(lagged)
            dpo = close - lagged_sma

        short_roc = int(self.config.coppock_short_roc)
        long_roc = int(self.config.coppock_long_roc)
        if len(self._closes) > long_roc:
            prev_short = self._closes[-1 - short_roc]
            prev_long = self._closes[-1 - long_roc]
            roc1 = ((close - prev_short) / prev_short * 100.0) if prev_short != 0.0 else 0.0
            roc2 = ((close - prev_long) / prev_long * 100.0) if prev_long != 0.0 else 0.0
            self._roc_sum.append(roc1 + roc2)
            coppock = wma_last(self._roc_sum, int(self.config.coppock_wma))

        long_sig = short_sig = False
        if (
            trade
            and cmf is not None
            and dpo is not None
            and coppock is not None
            and self._atr.initialized
            and self._prev_coppock is not None
        ):
            if cmf > 0.0 and dpo > 0.0 and coppock > 0.0:
                long_sig = crossed_over(self._prev_coppock, 0.0, coppock, 0.0)
            if cmf < 0.0 and dpo < 0.0 and coppock < 0.0:
                short_sig = crossed_under(self._prev_coppock, 0.0, coppock, 0.0)
            if short_sig:
                self._clear_long_brackets()
            if long_sig:
                self._clear_short_brackets()

        if coppock is not None:
            self._prev_coppock = coppock

        return long_sig, short_sig

    def _clear_long_brackets(self) -> None:
        self._long_stop = None
        self._long_tp = None

    def _clear_short_brackets(self) -> None:
        self._short_stop = None
        self._short_tp = None

    def _has_pending(self, target: int | None = None) -> bool:
        """ATR 退出优先撤销开仓单，保留必要的 reduce-only 委托。"""
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        pending = list({id(order): order for order in (*opened, *inflight)}.values())
        side = OrderSide.BUY if target == 1 else OrderSide.SELL if target == -1 else None
        opposite = (target == 1 and self.portfolio.is_net_short(trade_id)) or (target == -1 and self.portfolio.is_net_long(trade_id))
        for order in pending:
            if order.is_reduce_only:
                continue
            if (target is not None or self._exit_requested) and (side is None or order.side != side or opposite or self._exit_requested) and not order.is_pending_cancel:
                self.cancel_order(order)
        return bool(pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            self._sizing_rejected_side = 1 if side == OrderSide.BUY else -1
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
        """通过共享 V3 sizing 计算开仓量；平仓路径继续使用实际持仓量。"""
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
            emit_order_sizing_rejection(strategy_slug="cmf-dpo-coppock-atr-bracket-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="cmf-dpo-coppock-atr-bracket-flip", instrument_id=str(self.config.instrument_id), context={
            "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional,
        })
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._pending_reversal = None
        self._sizing_rejected_side = None
        self._exit_requested = False
        self._atr.reset()
        self._closes.clear()
        self._mf_volumes.clear()
        self._volumes.clear()
        self._roc_sum.clear()
        self._prev_coppock = None
        self._long_stop = None
        self._long_tp = None
        self._short_stop = None
        self._short_tp = None
