from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def _pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var**0.5


class BbBreakoutTrailLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    boll_length: PositiveInt = 20
    top_dev: PositiveFloat = 1.3
    trailing_pct: PositiveFloat = 2.0
    use_range: PositiveInt = 10
    breakout_lookback: PositiveInt = 10
    warmup_days: PositiveInt = 60


class BbBreakoutTrailLong(Strategy):
    """Bollinger upper-band breakout stop entry with percent trailing exit.

    FMZ index 4437 (布林均线突破_vnpy_botvs实现版.md). When flat and any of the
    last ``use_range`` highs exceeded the prior upper entry band, buy-stop at
    ``highest(high, breakout_lookback)``; while long trail exit at
    ``intra_high * (1 - trailing_pct/100)``. Source BTC hourly aggregation
    ``minute_use=6`` → ``6-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBreakoutTrailLongConfig) -> None:
        super().__init__(config)
        cap = max(int(config.boll_length), int(config.use_range), int(config.breakout_lookback)) + 5
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=cap)
        self._highs: deque[float] = deque(maxlen=cap)
        self._entry_ups: deque[float] = deque(maxlen=cap)
        # 只比较已经生成 Bollinger entry band 的 K 线，避免预热期历史长度错位。
        self._breakout_highs: deque[float] = deque(maxlen=cap)
        self._bb_mid = SimpleMovingAverage(int(config.boll_length))
        self._intra_high = 0.0
        self._trail_stop = 0.0
        self._pending_stop = 0.0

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
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            self._intra_high = max(self._intra_high, high)
            self._trail_stop = self._intra_high * (1.0 - float(self.config.trailing_pct) / 100.0)
            if low <= self._trail_stop:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._intra_high = 0.0
                self._trail_stop = 0.0
                is_long = False

        state = self._advance(bar, trade=True)
        if state is None:
            return

        if not is_long and state["cond1"]:
            entry_stop = state["entry_stop"]
            self._pending_stop = entry_stop
            if high >= entry_stop:
                self._enter(close)
                self._intra_high = max(high, entry_stop)
                self._trail_stop = self._intra_high * (1.0 - float(self.config.trailing_pct) / 100.0)
                self._pending_stop = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._highs.append(high)
        self._bb_mid.update_raw(close)
        if not self._bb_mid.initialized:
            return None

        stdev = _pine_stdev(self._closes, int(self.config.boll_length))
        if stdev is None:
            return None

        entry_up = float(self._bb_mid.value) + float(self.config.top_dev) * stdev
        self._entry_ups.append(entry_up)
        self._breakout_highs.append(high)

        use_range = int(self.config.use_range)
        lookback = int(self.config.breakout_lookback)
        if len(self._breakout_highs) < use_range + 1 or len(self._breakout_highs) < lookback:
            return None

        highs = list(self._breakout_highs)
        entry_ups = list(self._entry_ups)
        cond1 = any(highs[-i] > entry_ups[-i] for i in range(1, use_range + 1))
        entry_stop = max(highs[-lookback:])
        if not trade:
            return None
        return {"cond1": cond1, "entry_stop": entry_stop}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )

    def _qty(self, price: float):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross,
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
            emit_order_sizing_rejection(strategy_slug="bb-breakout-trail-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-breakout-trail-long", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._entry_ups.clear()
        self._breakout_highs.clear()
        self._bb_mid.reset()
        self._intra_high = 0.0
        self._trail_stop = 0.0
        self._pending_stop = 0.0
