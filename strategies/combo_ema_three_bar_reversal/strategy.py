from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def _ema_envelope_position(
    ema_value: float,
    current_high: float,
    current_low: float,
    previous_high: float,
    previous_low: float,
    previous_close: float,
    previous_position: int,
) -> int:
    """Return the persistent direction from the source EMA envelope rule."""
    highest = max(current_high, previous_high)
    lowest = min(current_low, previous_low)
    selected = lowest if lowest > ema_value or highest < ema_value else highest
    if selected > previous_close:
        return -1
    if selected < previous_close:
        return 1
    return previous_position


def _three_bar_position(
    first: tuple[float, float, float, float],
    middle: tuple[float, float, float, float],
    last: tuple[float, float, float, float],
    previous_position: int,
) -> int:
    """Return the persistent direction of the source three-bar pattern."""
    first_open, first_high, first_low, first_close = first
    _, middle_high, middle_low, _ = middle
    _, last_high, last_low, _ = last
    if (
        first_open > first_close
        and middle_high < first_high
        and middle_low < first_low
        and last_low > middle_low
        and last_high > middle_high
    ):
        return 1
    if (
        first_open < first_close
        and middle_high > first_high
        and middle_low > first_low
        and last_high < middle_high
        and last_low < middle_low
    ):
        return -1
    return previous_position


def _combined_signal(ema_position: int, prior_pattern_position: int, reverse: bool) -> int:
    """Combine matching states and optionally invert the resulting direction."""
    signal = ema_position if ema_position == prior_pattern_position else 0
    return -signal if reverse else signal


class ComboEmaThreeBarReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 14
    reverse: bool = False
    warmup_days: PositiveInt = 16


class ComboEmaThreeBarReversal(Strategy):
    """Daily EMA-envelope and lagged three-bar reversal strategy.

    This preserves the executable Pine logic from FMZ strategy 430264. The
    source description mentions 2/20 averages, but the code uses one EMA with
    a configurable default length of 14. Its date inputs are intentionally
    omitted because ``StartTrade`` is hard-coded to true in the source.
    """

    def __init__(self, config: ComboEmaThreeBarReversalConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self._ema = ExponentialMovingAverage(config.length)
        self._recent_bars: list[tuple[float, float, float, float]] = []
        self._ema_position = 0
        self._pattern_position = 0
        self._rejected_signal: int | None = None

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
            self._process_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._process_bar(bar)
        if signal is None:
            return
        if signal != self._rejected_signal:
            self._rejected_signal = None
        self._apply_signal(signal, bar.close.as_double())

    def _process_bar(self, bar: Bar) -> int | None:
        """Update persistent source states and return the current trade signal."""
        current = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._ema.update_raw(current[3])

        prior_pattern_position = self._pattern_position
        if len(self._recent_bars) == 2:
            self._pattern_position = _three_bar_position(
                self._recent_bars[0],
                self._recent_bars[1],
                current,
                self._pattern_position,
            )

        ready = self._ema.initialized and bool(self._recent_bars)
        if ready:
            previous = self._recent_bars[-1]
            self._ema_position = _ema_envelope_position(
                float(self._ema.value),
                current[1],
                current[2],
                previous[1],
                previous[2],
                previous[3],
                self._ema_position,
            )

        self._recent_bars.append(current)
        self._recent_bars = self._recent_bars[-2:]
        if not ready:
            return None
        return _combined_signal(
            self._ema_position,
            prior_pattern_position,
            self.config.reverse,
        )

    def _pending_orders(self) -> list:
        trade_id = self.config.instrument_id
        opened = self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _apply_signal(self, signal: int, price: float) -> None:
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL if signal == -1 else None
        pending = self._pending_orders()
        for order in pending:
            if order.is_reduce_only:
                continue
            opposite = (signal == 1 and is_short) or (signal == -1 and is_long)
            if (side is None or order.side != side or opposite) and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            # 反手先提交 reduce-only 平旧仓，等待真实空仓且没有在途单。
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._rejected_signal != signal:
            submitted = self._enter(side, price)
            if submitted is False:
                self._rejected_signal = signal

    def _enter(self, side: OrderSide, price: float) -> bool | None:
        try:
            quantity = self._qty(price)
        except RuntimeError:
            # 快照暂时不可用时不增仓，也不把可恢复故障锁成确定性拒绝。
            return None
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
        """当前权益与敞口快照先审计，再对交易所数量取整及验证最小订单。"""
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
                strategy_slug="combo-ema-three-bar-reversal", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="combo-ema-three-bar-reversal", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(),
                     "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._recent_bars.clear()
        self._ema_position = 0
        self._pattern_position = 0
        self._rejected_signal = None
