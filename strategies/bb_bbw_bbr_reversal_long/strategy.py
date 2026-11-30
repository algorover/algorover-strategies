from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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


class WilderRma:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, sample: float) -> float | None:
        if self.value is None:
            self._seed.append(sample)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + sample) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class BbBbwBbrReversalLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 20.0
    bbw3_level: PositiveFloat = 15.0
    bbr3_level: PositiveFloat = 0.45
    bbr_lower: PositiveFloat = 0.448
    bbr_upper: PositiveFloat = 0.456
    since_lowest_min: PositiveInt = 7
    since_lowest_max: PositiveInt = 57
    rsi_length: PositiveInt = 5
    rsi_exit: PositiveFloat = 70.0
    warmup_days: PositiveInt = 90


class BbBbwBbrReversalLong(Strategy):
    """Daily BB width/ratio reversal long with barssince pattern gate.

    FMZ index 3478 (Bollinger-Band-Reversal-Based-Quantitative-Strategy.md). Long when
    ``sincelowest`` window and current ``bbr`` sit in configured bands; exit when Wilder
    RSI exceeds 70. Pine uses ``mult=20`` on ``close[3]`` shifted bands. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBbwBbrReversalLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=length + 10)
        self._rsi_up = WilderRma(int(config.rsi_length))
        self._rsi_down = WilderRma(int(config.rsi_length))
        self._prev_close_rsi: float | None = None
        self._pattern_flags: deque[bool] = deque(maxlen=200)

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and state["exit_signal"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if state["entry_signal"] and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)

    def _barssince(self, flags: deque[bool]) -> int:
        for offset, flag in enumerate(reversed(flags)):
            if flag:
                return offset
        return 10_000

    def _bb_shift3_metrics(self, closes: list[float]) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        mult = float(self.config.bb_mult)
        if len(closes) < length + 3:
            return None
        window = closes[-(length + 3):-3]
        src3 = closes[-4]
        basis = sum(window) / length
        dev = mult * pstdev(window)
        upper = basis + dev
        lower = basis - dev
        if upper == lower:
            return None
        bbr3 = (src3 - lower) / (upper - lower)
        bbw3 = (upper - lower) / basis * 100.0
        return bbr3, bbw3, src3

    def _bb_metrics(
        self,
        closes: deque[float],
        *,
        mult: float,
    ) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(closes) < length:
            return None
        window = list(closes)[-length:]
        basis = sum(window) / length
        dev = mult * pstdev(window)
        upper = basis + dev
        lower = basis - dev
        close = window[-1]
        if upper == lower:
            return None
        bbr = (close - lower) / (upper - lower)
        bbw = (upper - lower) / basis * 100.0
        return bbr, bbw, close

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        change = close - self._prev_close_rsi if self._prev_close_rsi is not None else 0.0
        self._prev_close_rsi = close
        self._rsi_up.update(max(change, 0.0))
        self._rsi_down.update(max(-change, 0.0))
        self._closes.append(close)

        closes = list(self._closes)
        if len(closes) < int(self.config.bb_length) + 3:
            return None
        c0, c1, c2, c3, c4, c5, c6 = (
            closes[-1],
            closes[-2],
            closes[-3],
            closes[-4],
            closes[-5],
            closes[-6],
            closes[-7],
        )
        metrics3 = self._bb_shift3_metrics(closes)
        metrics0 = self._bb_metrics(self._closes, mult=float(self.config.bb_mult))
        if metrics3 is None or metrics0 is None:
            return None
        bbr3, bbw3, _ = metrics3
        bbr0, _, _ = metrics0
        pattern = (
            c6 > c3
            and c5 > c3
            and c4 > c3
            and c2 > c3
            and c1 > c3
            and c0 > c3
            and bbw3 > float(self.config.bbw3_level)
            and bbr3 < float(self.config.bbr3_level)
        )
        self._pattern_flags.append(pattern)
        since_lowest = self._barssince(self._pattern_flags)

        entry_signal = (
            since_lowest > int(self.config.since_lowest_min)
            and since_lowest < int(self.config.since_lowest_max)
            and bbr0 > float(self.config.bbr_lower)
            and bbr0 < float(self.config.bbr_upper)
        )

        rsi = 50.0
        if self._rsi_up.initialized and self._rsi_down.initialized:
            down = float(self._rsi_down.value)
            up = float(self._rsi_up.value)
            if down == 0.0:
                rsi = 100.0
            elif up == 0.0:
                rsi = 0.0
            else:
                rsi = 100.0 - (100.0 / (1.0 + up / down))
        exit_signal = rsi > float(self.config.rsi_exit)

        if not trade:
            return None
        return {"entry_signal": entry_signal, "exit_signal": exit_signal}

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
            emit_order_sizing_rejection(strategy_slug='bb-bbw-bbr-reversal-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-bbw-bbr-reversal-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi_up.reset()
        self._rsi_down.reset()
        self._prev_close_rsi = None
        self._pattern_flags.clear()
