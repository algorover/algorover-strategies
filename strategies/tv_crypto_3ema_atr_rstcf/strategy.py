from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-crypto-3ema-atr-rstcf"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class TvCrypto3EmaAtrRstcfConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ema_length: PositiveInt = 55
    middle_ema_length: PositiveInt = 21
    fast_ema_length: PositiveInt = 9
    atr_length: PositiveInt = 14
    take_profit_atr_mult: PositiveFloat = 3.0
    stop_loss_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class TvCrypto3EmaAtrRstcf(Strategy):
    """Long-only middle/slow EMA cross entry with fast/middle cross exit and ATR bracket."""

    def __init__(self, config: TvCrypto3EmaAtrRstcfConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._slow = ExponentialMovingAverage(int(config.slow_ema_length))
        self._middle = ExponentialMovingAverage(int(config.middle_ema_length))
        self._fast = ExponentialMovingAverage(int(config.fast_ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_middle: float | None = None
        self._prev_slow: float | None = None
        self._prev_fast: float | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        iid = self.config.instrument_id
        metrics = self._update_indicators(bar)
        if metrics is None:
            return
        go_long, close_long, atr = metrics
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        if self._exit_pending:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long:
            if self._target_price is not None and high >= self._target_price:
                self._latch_exit(True)
                return
            if self._stop_price is not None and low <= self._stop_price:
                self._latch_exit(True)
                return
            if close_long:
                self._latch_exit(True)
                return
        if go_long and not is_long and not self._has_pending():
            self._enter(close, atr)

    def _update_indicators(self, bar: Bar) -> tuple[bool, bool, float] | None:
        close = bar.close.as_double()
        self._slow.update_raw(close)
        self._middle.update_raw(close)
        self._fast.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)
        if not all(x.initialized for x in (self._slow, self._middle, self._fast, self._atr)):
            return None
        middle = float(self._middle.value)
        slow = float(self._slow.value)
        fast = float(self._fast.value)
        go_long = close_long = False
        if self._prev_middle is not None and self._prev_slow is not None and self._prev_fast is not None:
            go_long = _crossed_over(self._prev_middle, self._prev_slow, middle, slow)
            close_long = _crossed_under(self._prev_fast, self._prev_middle, fast, middle)
        self._prev_middle, self._prev_slow, self._prev_fast = middle, slow, fast
        return go_long, close_long, float(self._atr.value)

    def _enter(self, close: float, atr: float) -> None:
        qty = self._qty(close)
        if qty is None:
            return
        self._target_price = close + atr * float(self.config.take_profit_atr_mult)
        self._stop_price = close - atr * float(self.config.stop_loss_atr_mult)
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=float(self.instrument.min_quantity) if self.instrument.min_quantity else None,
                min_notional=float(self.instrument.min_notional) if self.instrument.min_notional else None,
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id), error=error)
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
            },
        )
        return quantity

    def _latch_exit(self, in_position: bool) -> bool:
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        self._stop_price = self._target_price = None
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )
