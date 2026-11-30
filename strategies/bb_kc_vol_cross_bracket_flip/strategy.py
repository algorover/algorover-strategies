from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _population_stdev(values: list[float]) -> tuple[float, float]:
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return mean, sqrt(variance)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _PineEma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
            return self.value
        alpha = 2.0 / (self.period + 1.0)
        self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _WilderAtr:
    """Pine ``ta.atr`` (Wilder RMA) used inside ``ta.kc``."""

    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._pending.clear()


class BbKcVolCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    kc_length: PositiveInt = 20
    kc_mult: PositiveFloat = 2.2
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    volume_ma_length: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 1.5
    trail_stop_pct: PositiveFloat = 2.0
    bars_in_trade: PositiveInt = 20
    warmup_days: PositiveInt = 30


class BbKcVolCrossBracketFlip(Strategy):
    """BB/KC upper-band cross with volume filter, percent stop and trail.

    FMZ index 4874 (Gradual-BB-KC-Trend-Strategy.md). Long on KC upper crossing
    above BB upper with volume above its MA; short on KC lower crossing below BB
    lower with the same volume filter. Force exit once ``bar_counter`` exceeds
    ``bars_in_trade`` (Pine increments the counter on the entry bar). Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Review 2026-08-20: KC range uses
    Wilder ATR; timed exit only (stop/trail in Pine sit behind ``close_all``).
    """

    def __init__(self, config: BbKcVolCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._kc_ema = _PineEma(int(config.kc_length))
        self._kc_atr = _WilderAtr(int(config.kc_length))
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._prev_kc_upper: float | None = None
        self._prev_kc_lower: float | None = None
        self._prev_bb_upper: float | None = None
        self._prev_bb_lower: float | None = None
        self._bar_counter = 0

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            self._bar_counter += 1
            self._manage_exits(bar)
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)

        bands = self._advance(bar, trade=True)
        if bands is None or self._has_pending():
            return
        long_sig, short_sig = bands
        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_long(trade_id):
                self._open(OrderSide.BUY, bar.close.as_double())
        elif short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not self.portfolio.is_net_short(trade_id):
                self._open(OrderSide.SELL, bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        kc_mid = self._kc_ema.update(close)
        atr = self._kc_atr.update(high, low, close)
        if (
            len(self._closes) < self.config.bb_length
            or len(self._volumes) < self.config.volume_ma_length
            or kc_mid is None
            or atr is None
        ):
            return None
        bb_mid, bb_dev = _population_stdev(list(self._closes))
        bb_upper = bb_mid + float(self.config.bb_mult) * bb_dev
        bb_lower = bb_mid - float(self.config.bb_mult) * bb_dev
        kc_upper = kc_mid + float(self.config.kc_mult) * atr
        kc_lower = kc_mid - float(self.config.kc_mult) * atr
        vol_ma = sum(self._volumes) / len(self._volumes)
        long_sig = False
        short_sig = False
        if (
            self._prev_kc_upper is not None
            and self._prev_bb_upper is not None
            and self._prev_kc_lower is not None
            and self._prev_bb_lower is not None
            and trade
        ):
            long_sig = (
                _crossed_over(self._prev_kc_upper, self._prev_bb_upper, kc_upper, bb_upper)
                and volume > vol_ma
            )
            short_sig = (
                _crossed_under(self._prev_kc_lower, self._prev_bb_lower, kc_lower, bb_lower)
                and volume > vol_ma
            )
        self._prev_kc_upper = kc_upper
        self._prev_kc_lower = kc_lower
        self._prev_bb_upper = bb_upper
        self._prev_bb_lower = bb_lower
        if not trade:
            return None
        return long_sig, short_sig

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        # Pine sets bar_counter := 1 then increments on the same bar → 2.
        self._bar_counter = 2
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _manage_exits(self, bar: Bar) -> None:
        trade_id = self.config.instrument_id
        if self._bar_counter > int(self.config.bars_in_trade):
            self.close_all_positions(trade_id, reduce_only=True)
            self._reset_trade()

    def _reset_trade(self) -> None:
        # 退出或重置后清空本次持仓计数，保持原有生命周期语义。
        self._bar_counter = 0

    def _has_pending(self) -> bool:
        # 开仓前阻止同一策略的未完成订单重复占用预留敞口。
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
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
            emit_order_sizing_rejection(strategy_slug='bb-kc-vol-cross-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-kc-vol-cross-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._kc_ema.reset()
        self._kc_atr.reset()
        self._prev_kc_upper = None
        self._prev_kc_lower = None
        self._prev_bb_upper = None
        self._prev_bb_lower = None
        self._reset_trade()
