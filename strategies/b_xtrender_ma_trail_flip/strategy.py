from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Rma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._sum = 0.0
        self._count = 0
        self.value = 0.0
        self.initialized = False

    def update(self, sample: float) -> None:
        if not self.initialized:
            self._sum += sample
            self._count += 1
            if self._count == self.period:
                self.value = self._sum / self.period
                self.initialized = True
            return
        self.value = (self.value * (self.period - 1) + sample) / self.period

    def reset(self) -> None:
        self.__init__(self.period)


class _SeriesWilderRsi:
    """Wilder RSI on an arbitrary scalar series (Pine ``rsi(source, length)``)."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._up = _Rma(period)
        self._down = _Rma(period)
        self._prev: float | None = None
        self.value = 50.0
        self.initialized = False

    def update(self, sample: float) -> None:
        if self._prev is None:
            self._prev = sample
            return
        change = sample - self._prev
        self._prev = sample
        self._up.update(max(change, 0.0))
        self._down.update(max(-change, 0.0))
        if not (self._up.initialized and self._down.initialized):
            return
        self.initialized = True
        if self._down.value == 0.0:
            self.value = 100.0
        elif self._up.value == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - (100.0 / (1.0 + self._up.value / self._down.value))

    def reset(self) -> None:
        self.__init__(self.period)


def _stance_signals(
    short_xt: float,
    long_xt: float,
    close: float,
    ma: float,
    *,
    use_ma_filter: bool,
) -> tuple[bool, bool, bool, bool]:
    ma_long = close > ma if use_ma_filter else True
    ma_short = close < ma if use_ma_filter else True
    long_sig = short_xt > 0.0 and long_xt > 0.0 and ma_long
    close_long = short_xt < 0.0 or long_xt < 0.0
    short_sig = short_xt < 0.0 and long_xt < 0.0 and ma_short
    close_short = short_xt > 0.0 or long_xt > 0.0
    return long_sig, close_long, short_sig, close_short


class BXtrenderMaTrailFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_l1: PositiveInt = 5
    short_l2: PositiveInt = 20
    short_l3: PositiveInt = 15
    long_l1: PositiveInt = 20
    long_l2: PositiveInt = 15
    use_ma_filter: bool = True
    ma_filter_length: PositiveInt = 200
    ma_filter_ema: bool = True
    trail_pct: PositiveFloat = 20.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 250


class BXtrenderMaTrailFlip(Strategy):
    """B-Xtrender oscillator stance entries with MA filter and percent trailing stop.

    FMZ index 4624 (指数均线交叉B-Xtrender策略B-Xtrender-Exponential-Moving-Average-
    Crossover-Strategy.md). Executable Pine: ``shortTermXtrender = rsi(ema5-ema20,15)-50``,
    ``longTermXtrender = rsi(ema20,15)-50``; long when both > 0 and optional close > MA200;
    short when both < 0 and close < MA; signal closes on zero-line loss; trailing stop at
  ``close * trail_pct/100`` ratcheting via ``max``/``min``. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BXtrenderMaTrailFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_short_fast = ExponentialMovingAverage(int(config.short_l1))
        self._ema_short_slow = ExponentialMovingAverage(int(config.short_l2))
        self._ema_long = ExponentialMovingAverage(int(config.long_l1))
        self._ma_filter = (
            ExponentialMovingAverage(int(config.ma_filter_length))
            if config.ma_filter_ema
            else SimpleMovingAverage(int(config.ma_filter_length))
        )
        self._short_rsi = _SeriesWilderRsi(int(config.short_l3))
        self._long_rsi = _SeriesWilderRsi(int(config.long_l2))
        self._long_stop = 0.0
        self._short_stop = 0.0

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

        if is_long and self._long_stop > 0.0 and low <= self._long_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_stop = 0.0
            is_long = False
        elif is_short and self._short_stop > 0.0 and high >= self._short_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_stop = 0.0
            is_short = False

        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        long_sig, close_long, short_sig, close_short = state

        if close_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._long_stop = 0.0
            is_long = False
        if close_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._short_stop = 0.0
            is_short = False

        if long_sig and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._short_stop = 0.0
                is_short = False
            self._enter(OrderSide.BUY, close)
            is_long = True

        if short_sig and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._long_stop = 0.0
                is_long = False
            self._enter(OrderSide.SELL, close)
            is_short = True

        sl_dist = close * float(self.config.trail_pct) / 100.0
        if self.portfolio.is_net_long(self.config.instrument_id):
            candidate = close - sl_dist
            self._long_stop = max(candidate, self._long_stop) if self._long_stop > 0.0 else candidate
        else:
            self._long_stop = 0.0

        if self.portfolio.is_net_short(self.config.instrument_id):
            candidate = close + sl_dist
            self._short_stop = min(candidate, self._short_stop) if self._short_stop > 0.0 else candidate
        else:
            self._short_stop = 0.0

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        self._ema_short_fast.update_raw(close)
        self._ema_short_slow.update_raw(close)
        self._ema_long.update_raw(close)
        self._ma_filter.update_raw(close)

        if not (
            self._ema_short_fast.initialized
            and self._ema_short_slow.initialized
            and self._ema_long.initialized
            and self._ma_filter.initialized
        ):
            return None

        diff = float(self._ema_short_fast.value) - float(self._ema_short_slow.value)
        self._short_rsi.update(diff)
        self._long_rsi.update(float(self._ema_long.value))
        if not (self._short_rsi.initialized and self._long_rsi.initialized):
            return None

        short_xt = self._short_rsi.value - 50.0
        long_xt = self._long_rsi.value - 50.0
        if not trade:
            return None

        return _stance_signals(
            short_xt,
            long_xt,
            close,
            float(self._ma_filter.value),
            use_ma_filter=self.config.use_ma_filter,
        )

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
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="b-xtrender-ma-trail-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="b-xtrender-ma-trail-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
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
        self._ema_short_fast.reset()
        self._ema_short_slow.reset()
        self._ema_long.reset()
        self._ma_filter.reset()
        self._short_rsi.reset()
        self._long_rsi.reset()
        self._long_stop = 0.0
        self._short_stop = 0.0
