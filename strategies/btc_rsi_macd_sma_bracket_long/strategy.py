from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self._prev_line: float | None = None
        self._prev_signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.line = float(self.fast.value) - float(self.slow.value)
            self.signal.update_raw(self.line)

    def crossed_over(self) -> bool:
        if not self.initialized or self._prev_line is None or self._prev_signal is None:
            return False
        return self._prev_line <= self._prev_signal and self.line > float(self.signal.value)

    def crossed_under(self) -> bool:
        if not self.initialized or self._prev_line is None or self._prev_signal is None:
            return False
        return self._prev_line >= self._prev_signal and self.line < float(self.signal.value)

    def finalize_bar(self) -> None:
        if self.initialized:
            self._prev_line = self.line
            self._prev_signal = float(self.signal.value)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self._prev_line = None
        self._prev_signal = None


class BtcRsiMacdSmaBracketLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_lower: PositiveFloat = 20.0
    rsi_upper: PositiveFloat = 30.0
    atr_length: PositiveInt = 14
    sma_fast_length: PositiveInt = 20
    sma_medium_length: PositiveInt = 50
    sma_slow_length: PositiveInt = 200
    risk_pct: PositiveFloat = 0.005
    warmup_days: PositiveInt = 250


class BtcRsiMacdSmaBracketLong(Strategy):
    """BTC long-only RSI recovery plus MACD cross under stacked SMAs with brackets.

    FMZ index 3893 (Multi-indicator-BTC-Trading-Strategy.md). Executable Pine v4:
    long when (RSI in 20–30 after prior outside band) OR (prior RSI above upper with
    MACD cross up and close below SMA20/50/200); percent stop and ATR take-profit at
    entry; trail stop to bar high when RSI>=50; exit on MACD crossunder. Long-only.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` sizing.
    """

    def __init__(self, config: BtcRsiMacdSmaBracketLongConfig) -> None:
        super().__init__(config)
        if config.rsi_lower >= config.rsi_upper:
            raise ValueError("rsi_lower must be less than rsi_upper")
        if not (
            config.sma_fast_length < config.sma_medium_length < config.sma_slow_length
        ):
            raise ValueError("SMA lengths must satisfy fast < medium < slow")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._macd = _Macd(12, 26, 9)
        self._sma_fast = SimpleMovingAverage(int(config.sma_fast_length))
        self._sma_medium = SimpleMovingAverage(int(config.sma_medium_length))
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._prev_rsi: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long and self._bracket_hit(high=high, low=low):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            is_long = False

        long_entry, exit_signal, trail_stop, rsi_value = self._advance(bar, trade=True)

        if is_long and trail_stop is not None:
            self._stop_price = max(self._stop_price, trail_stop)

        if is_long and exit_signal:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()
            return

        if not is_long and long_entry and not self._has_pending():
            close = bar.close.as_double()
            self._enter(close)
            self._arm_brackets(entry=close, high=high)

        if is_long and rsi_value is not None and rsi_value >= 50.0:
            self._stop_price = max(self._stop_price, high)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float | None, float | None]:
        close = bar.close.as_double()
        self._rsi.handle_bar(bar)
        self._macd.update_raw(close)
        self._sma_fast.update_raw(close)
        self._sma_medium.update_raw(close)
        self._sma_slow.update_raw(close)
        self._atr.handle_bar(bar)

        long_entry = exit_signal = False
        trail_stop: float | None = None
        rsi_value: float | None = None

        if (
            trade
            and self._rsi.initialized
            and self._macd.initialized
            and self._sma_fast.initialized
            and self._sma_medium.initialized
            and self._sma_slow.initialized
            and self._atr.initialized
            and self._prev_rsi is not None
        ):
            rsi_value = float(self._rsi.value)
            prev_rsi = self._prev_rsi
            rsi_lower = float(self.config.rsi_lower)
            rsi_upper = float(self.config.rsi_upper)
            sma_fast = float(self._sma_fast.value)
            sma_medium = float(self._sma_medium.value)
            sma_slow = float(self._sma_slow.value)

            branch_a = (
                rsi_value > rsi_lower
                and rsi_value < rsi_upper
                and prev_rsi < rsi_lower
            )
            branch_b = (
                prev_rsi > rsi_upper
                and self._macd.crossed_over()
                and close < sma_fast
                and close < sma_medium
                and close < sma_slow
            )
            long_entry = branch_a or branch_b
            exit_signal = self._macd.crossed_under()
            if rsi_value >= 50.0 and self.portfolio.is_net_long(self.config.instrument_id):
                trail_stop = bar.high.as_double()

        if self._rsi.initialized:
            self._prev_rsi = float(self._rsi.value)
        self._macd.finalize_bar()
        return long_entry, exit_signal, trail_stop, rsi_value

    def _arm_brackets(self, *, entry: float, high: float) -> None:
        atr = float(self._atr.value)
        risk = float(self.config.risk_pct)
        self._stop_price = entry - risk * entry
        self._take_profit_price = entry + atr
        if float(self._rsi.value) >= 50.0:
            self._stop_price = max(self._stop_price, high)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        return low <= self._stop_price or high >= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )

    def _qty(self, price: float):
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
            emit_order_sizing_rejection(strategy_slug="btc-rsi-macd-sma-bracket-long", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-rsi-macd-sma-bracket-long",
            instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._macd.reset()
        self._sma_fast.reset()
        self._sma_medium.reset()
        self._sma_slow.reset()
        self._atr.reset()
        self._prev_rsi = None
        self._clear_brackets()
