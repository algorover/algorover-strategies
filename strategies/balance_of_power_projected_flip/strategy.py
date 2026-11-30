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
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineEma:
    def __init__(self, period: int) -> None:
        self._period = period
        self._alpha = 2.0 / (period + 1.0)
        self._count = 0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            self._count = 1
            return None
        self.value = self._alpha * value + (1.0 - self._alpha) * self.value
        self._count += 1
        if self._count < self._period:
            return None
        return self.value

    def reset(self) -> None:
        self.value = None
        self._count = 0


class BalanceOfPowerProjectedFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_periods: tuple[int, ...] = (3, 6, 9, 12, 18)
    notional_fraction: PositiveFloat = 0.30
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = None
    warmup_days: PositiveInt = 60


class BalanceOfPowerProjectedFlip(Strategy):
    """Balance-of-Power projected line zero-cross flip.

    FMZ index 4652 (振荡平衡策略Oscillation-Balance-Strategy.md).
    Executable Pine: ``BoP = (close-open)/(high-low)``; ``sumEMA`` averages BoP and
    EMA(BoP,3..18); ``projected = sumEMA + (sumEMA - sumEMA[2])``; long on
    ``crossover(projected,0)``, short on ``crossunder``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BalanceOfPowerProjectedFlipConfig) -> None:
        super().__init__(config)
        if config.notional_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self._emas = {p: _PineEma(p) for p in config.ema_periods}
        self._sum_history: deque[float] = deque(maxlen=3)
        self._prev_projected: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        projected = self._advance(bar, trade=False)
        if projected is None or self._has_pending():
            return

        long_sig = (
            self._prev_projected is not None
            and self._prev_projected <= 0.0
            and projected > 0.0
        )
        short_sig = (
            self._prev_projected is not None
            and self._prev_projected >= 0.0
            and projected < 0.0
        )
        self._prev_projected = projected

        if not long_sig and not short_sig:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        close = bar.close.as_double()

        if long_sig and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        span = high - low
        if span <= 1e-12:
            bop = 0.0
        else:
            bop = (bar.close.as_double() - bar.open.as_double()) / span

        ema_vals: list[float | None] = [ema.update(bop) for ema in self._emas.values()]
        if any(val is None for val in ema_vals):
            return None
        ema_vals_f = [float(val) for val in ema_vals]
        sum_ema = (bop + sum(ema_vals_f)) / (1.0 + len(ema_vals_f))
        self._sum_history.append(sum_ema)
        if len(self._sum_history) < 3:
            return None
        projected = sum_ema + (sum_ema - self._sum_history[0])
        return projected

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction), max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage), price=price, contract_multiplier=float(self.instrument.multiplier), current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved)
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="balance-of-power-projected-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="balance-of-power-projected-flip", instrument_id=str(self.config.instrument_id), context={"initial_capital": decision.initial_capital, "leverage": decision.leverage, "order_fraction": decision.order_fraction, "target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        for ema in self._emas.values():
            ema.reset()
        self._sum_history.clear()
        self._prev_projected = None
