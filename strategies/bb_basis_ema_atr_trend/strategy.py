from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange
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
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class BbBasisEmaAtrTrendConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    fast_ma_length: PositiveInt = 40
    slow_ma_length: PositiveInt = 120
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 4.0
    warmup_days: PositiveInt = 90


class BbBasisEmaAtrTrend(Strategy):
    """BB basis trend filter with dual EMA entries and ATR bracket stop.

    FMZ index 3360 (Bollinger-Bands-Based-Trend-Following-Strategy.md). Long when
    ``close > basis`` and ``fast > slow``; exit long on ``crossunder(fast, slow)``
    with ``slow > fast``. Short when ``close < basis`` and ``slow > fast``; exit
    short on ``crossover(fast, slow)`` with ``fast > slow``. Entry bar sets
    ``close ± atr_stop_mult * ATR`` stop (Pine uses 4×ATR). Source ``period: 1m``
    → ``1-MINUTE-LAST-EXTERNAL``. Pine risk-sized qty replaced by
    ``notional_fraction``.

    Changelog 2026-08-14: initial port.
    Changelog 2026-08-14 review: match Pine bar order (long entry → close long →
    short entry → close short); allow flip from opposite side without waiting
    for EMA cross exit.
    """

    def __init__(self, config: BbBasisEmaAtrTrendConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 2)
        self._fast = _PineEma(int(config.fast_ma_length))
        self._slow = _PineEma(int(config.slow_ma_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._vol_stop: float = 0.0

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
        state = self._advance(bar, trade=True)
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        basis, fast, slow, atr = state
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        cross_up = (
            prev_fast is not None
            and prev_slow is not None
            and prev_fast <= prev_slow
            and fast > slow
        )
        cross_down = (
            prev_fast is not None
            and prev_slow is not None
            and prev_fast >= prev_slow
            and fast < slow
        )

        if is_long and self._vol_stop > 0.0 and low <= self._vol_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._vol_stop = 0.0
            is_long = False
        elif is_short and self._vol_stop > 0.0 and high >= self._vol_stop:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._vol_stop = 0.0
            is_short = False

        long_entry = close > basis and fast > slow
        short_entry = close < basis and slow > fast
        exit_long = cross_down and slow > fast
        exit_short = cross_up and fast > slow

        # Mirror Pine statement order on each bar.
        if long_entry:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
                self._vol_stop = 0.0
            if not is_long and not self._has_pending():
                self._vol_stop = close - float(self.config.atr_stop_mult) * atr
                self._enter(OrderSide.BUY, close)
                is_long = True

        if exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._vol_stop = 0.0
            is_long = False

        if short_entry:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                self._vol_stop = 0.0
            if not is_short and not self._has_pending():
                self._vol_stop = close + float(self.config.atr_stop_mult) * atr
                self._enter(OrderSide.SELL, close)
                is_short = True

        if exit_short and is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._vol_stop = 0.0

        self._prev_fast = fast
        self._prev_slow = slow

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._fast.update(close)
        self._slow.update(close)
        self._atr.update_raw(high, low, close)

        length = int(self.config.bb_length)
        if (
            len(self._closes) < length
            or not self._fast.initialized
            or not self._slow.initialized
            or not self._atr.initialized
        ):
            return None

        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * pstdev(window)
        fast = float(self._fast.value)
        slow = float(self._slow.value)
        atr = float(self._atr.value)

        if not trade:
            self._prev_fast = fast
            self._prev_slow = slow
            return None
        return basis, fast, slow, atr

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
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
            emit_order_sizing_rejection(strategy_slug='bb-basis-ema-atr-trend', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-basis-ema-atr-trend', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._vol_stop = 0.0
