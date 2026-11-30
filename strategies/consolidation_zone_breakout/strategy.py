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


class ConsolidationZoneBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    loopback_period: PositiveInt = 10
    min_consolidation_length: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 60


class ConsolidationZoneBreakout(Strategy):
    """ZigZag pivot consolidation zone breakout long/short.

    FMZ index 3011 (基于价格区间和突破的高效量化交易策略Price-Range-and-Breakout-Based-Efficient-Quantitative-Trading-Strategy.md).
    Executable Pine: when pivot ``pp`` breaks ``condhigh``/``condlow`` after min consolidation,
    enter long/short and close opposite first. Source ``period: 5d`` mapped to
    ``1-DAY-LAST-EXTERNAL`` daily bars (pulled 120d).
    ``notional_fraction`` replaces default qty.
    """

    def __init__(self, config: ConsolidationZoneBreakoutConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        prd = int(config.loopback_period)
        cons = int(config.min_consolidation_length)
        self._highs: deque[float] = deque(maxlen=prd)
        self._lows: deque[float] = deque(maxlen=prd)
        self._cons_highs: deque[float] = deque(maxlen=cons)
        self._cons_lows: deque[float] = deque(maxlen=cons)
        self._dirs: deque[int] = deque(maxlen=1100)
        self._zzs: deque[float | None] = deque(maxlen=1100)
        self._dir = 0
        self._pp: float | None = None
        self._conscnt = 0
        self._condhigh: float | None = None
        self._condlow: float | None = None

    # 单根反手目标仅在旧仓真实平掉前保留，提交新开仓后立即清除。
    _pending_target = 0
    _closing_for_reversal = False
    _blocked_signal = 0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        breakout_up, breakout_down = self._advance(bar)
        desired = 1 if breakout_up else -1 if breakout_down else 0
        if desired == 0:
            self._blocked_signal = 0
        elif desired != self._blocked_signal:
            # 后来的反向目标覆盖旧目标；相同 sizing 拒绝不逐根重试。
            self._pending_target = desired
            self._blocked_signal = 0
        if self._pending_target:
            self._rebalance(self._pending_target, bar.close.as_double())

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _rebalance(self, desired: int, price: float) -> None:
        """先撤旧开仓、reduce-only 平旧仓，确认 flat 后才提交新目标。"""
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        side = OrderSide.BUY if desired == 1 else OrderSide.SELL
        pending = self._pending_orders()
        opening = [order for order in pending if not order.is_reduce_only]
        for order in opening:
            if (order.side != side or (desired == 1 and is_short) or (desired == -1 and is_long)) and not order.is_pending_cancel:
                self.cancel_order(order)
        if opening:
            return
        if (desired == 1 and is_long) or (desired == -1 and is_short):
            if self._closing_for_reversal:
                # 新信号回到原方向时，只取消反手平仓，不取消保护平仓。
                for order in pending:
                    if order.is_reduce_only and not order.is_pending_cancel:
                        self.cancel_order(order)
                if pending:
                    return
                self._closing_for_reversal = False
            self._pending_target = 0
            return
        if pending:
            return
        if is_long or is_short:
            if not self._closing_for_reversal:
                self._closing_for_reversal = True
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._closing_for_reversal = False
        self._pending_target = 0
        if not self._enter(side, price):
            self._blocked_signal = desired
            return
        # 真实交易所拒绝/取消后，同一连续信号也不得逐 bar 重投。
        self._blocked_signal = desired

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        prd = int(self.config.loopback_period)
        conslen = int(self.config.min_consolidation_length)

        self._highs.append(high)
        self._lows.append(low)
        self._cons_highs.append(high)
        self._cons_lows.append(low)

        breakout_up = breakout_down = False
        if len(self._highs) < prd:
            return breakout_up, breakout_down

        has_hb = high == max(self._highs)
        has_lb = low == min(self._lows)

        if has_hb and not has_lb:
            self._dir = 1
            zz = high
        elif has_lb and not has_hb:
            self._dir = -1
            zz = low
        elif has_hb and has_lb:
            zz = high if self._dir == 1 else low
        else:
            zz = None

        self._dirs.append(self._dir)
        self._zzs.append(zz if zz is not None else None)

        prev_pp = self._pp
        pp = self._compute_pp()
        self._pp = pp

        changed_pp = prev_pp is not None and pp is not None and pp != prev_pp
        if changed_pp:
            if (
                self._conscnt > conslen
                and self._condhigh is not None
                and self._condlow is not None
                and pp is not None
            ):
                if pp > self._condhigh:
                    breakout_up = True
                if pp < self._condlow:
                    breakout_down = True

            in_zone = (
                self._conscnt > 0
                and pp is not None
                and self._condhigh is not None
                and self._condlow is not None
                and pp <= self._condhigh
                and pp >= self._condlow
            )
            if in_zone:
                self._conscnt += 1
            else:
                self._conscnt = 0
        else:
            self._conscnt += 1

        if self._conscnt >= conslen and len(self._cons_highs) >= conslen:
            if self._conscnt == conslen:
                self._condhigh = max(self._cons_highs)
                self._condlow = min(self._cons_lows)
            else:
                if self._condhigh is not None:
                    self._condhigh = max(self._condhigh, high)
                if self._condlow is not None:
                    self._condlow = min(self._condlow, low)

        return breakout_up, breakout_down

    def _compute_pp(self) -> float | None:
        if not self._dirs:
            return None
        current_dir = self._dirs[-1]
        pp: float | None = None
        for i in range(len(self._dirs) - 1, -1, -1):
            if self._dirs[i] != current_dir:
                break
            zz = self._zzs[i]
            if zz is None:
                continue
            if pp is None:
                pp = zz
            elif current_dir == 1 and zz > pp:
                pp = zz
            elif current_dir == -1 and zz < pp:
                pp = zz
        return pp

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
        """按 Runtime 当前权益、已成交及未成交开仓敞口裁剪订单。"""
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
                strategy_slug="consolidation-zone-breakout", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="consolidation-zone-breakout", instrument_id=str(self.config.instrument_id),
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
        self._pending_target = 0
        self._closing_for_reversal = False
        self._blocked_signal = 0
        self._highs.clear()
        self._lows.clear()
        self._cons_highs.clear()
        self._cons_lows.clear()
        self._dirs.clear()
        self._zzs.clear()
        self._dir = 0
        self._pp = None
        self._conscnt = 0
        self._condhigh = None
        self._condlow = None
