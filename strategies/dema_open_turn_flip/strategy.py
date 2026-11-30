from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Ema:
    """Pine ``ta.ema``: SMA seed then exponential."""

    def __init__(self, length: int) -> None:
        self.length = int(length)
        self._pending: list[float] = []
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            return self.value
        alpha = 2.0 / (self.length + 1.0)
        self.value = alpha * src + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class _Dema:
    """Pine DEMA: ``2 * ema(src) - ema(ema(src))``."""

    def __init__(self, length: int) -> None:
        self._ema1 = _Ema(length)
        self._ema2 = _Ema(length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        e1 = self._ema1.update(src)
        if e1 is None:
            return None
        e2 = self._ema2.update(e1)
        if e2 is None:
            return None
        self.value = 2.0 * e1 - e2
        return self.value

    def reset(self) -> None:
        self._ema1.reset()
        self._ema2.reset()
        self.value = None


class DemaOpenTurnFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_period: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.67
    max_hold_bars: PositiveInt = 84
    warmup_days: PositiveInt = 90


class DemaOpenTurnFlip(Strategy):
    """DEMA(open) turn flip: value crosses its previous bar.

    FMZ index 4560 (开敞包围式开高价交叉交易策略Open-High-Cross-Over-Trading-Strategy.md).
    Executable Pine comments out closeSeries; ``x = openSeries[1]`` and
    ``crossover(openSeries, x)`` / ``crossunder`` drive long/short entries. Default
    DEMA(open, 14). Alternate ``request.security`` resolution ``120`` (2h) with
    chart ``period: 1d`` maps to ``2-HOUR-LAST-EXTERNAL``. Trailing-stop and
    opposite-cross ``strategy.exit`` blocks are commented out in Pine and omitted.
    ``order_fraction`` replaces Pine default sizing.
    """

    def __init__(self, config: DemaOpenTurnFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._held_bars = 0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._open_ma = _Dema(int(config.ma_period))
        self._prev_open_ma: float | None = None
        self._prev_prev_open_ma: float | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._holding_limit_reached():
            return
        if self._has_pending():
            return
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        open_ma = self._open_ma.update(bar.open.as_double())
        long_sig = short_sig = False
        if (
            trade
            and open_ma is not None
            and self._prev_open_ma is not None
            and self._prev_prev_open_ma is not None
        ):
            # crossover(openSeries, openSeries[1])
            long_sig = _crossed_over(
                self._prev_open_ma,
                self._prev_prev_open_ma,
                open_ma,
                self._prev_open_ma,
            )
            short_sig = _crossed_under(
                self._prev_open_ma,
                self._prev_prev_open_ma,
                open_ma,
                self._prev_open_ma,
            )
        if open_ma is not None:
            self._prev_prev_open_ma = self._prev_open_ma
            self._prev_open_ma = open_ma
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="dema-open-turn-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="dema-open-turn-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _holding_limit_reached(self) -> bool:
        if self.portfolio.is_flat(self.config.instrument_id):
            self._held_bars = 0
            return False
        self._held_bars += 1
        if self._held_bars < self.config.max_hold_bars:
            return False
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        return True

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._held_bars = 0
        self._open_ma.reset()
        self._prev_open_ma = None
        self._prev_prev_open_ma = None
