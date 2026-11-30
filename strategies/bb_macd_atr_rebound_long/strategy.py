from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self._prev_line: float | None = None
        self._prev_delta: float | None = None

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def delta(self) -> float:
        return self.line - float(self.signal.value)

    @property
    def prev_line(self) -> float | None:
        return self._prev_line

    @property
    def prev_delta(self) -> float | None:
        return self._prev_delta

    def update_raw(self, close: float) -> None:
        if self.initialized:
            self._prev_line = self.line
            self._prev_delta = self.delta
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0
        self._prev_line = None
        self._prev_delta = None


class BbMacdAtrReboundLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    atr_length: PositiveInt = 26
    atr_multiplier: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90


class BbMacdAtrReboundLong(Strategy):
    """Lower-band touch with MACD rebound entry and ATR ratchet stop.

    FMZ index 3330 (Trading-Strategy-Based-on-Bollinger-Bands-and-MACD.md). Executable
    Pine sets ``touched_lower_bb`` when ``low <= BOLL_lower``; buy when flat and
    ``(touched_lower_bb and MACD > aMACD) or expected_rebound`` where expected_rebound
    compares MACD slope and histogram shrink. Exit when ``close <= stop_loss_price``
    with ``stop_loss_price := max(stop_loss_price, close - ATR*mult)``. Long-only.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``TARGET_PROFIT_MODE`` default
    false — risk-reward exit omitted. Review 2026-08-14: position state from
    ``portfolio.is_net_long`` (not a local flag).
    """

    def __init__(self, config: BbMacdAtrReboundLongConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._touched_lower_bb = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trailing_buffer = 0.0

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
        if state is None or self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._stop_price = max(self._stop_price, close - self._trailing_buffer)
            if close <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_trade_state()
                is_long = False
        if not is_long and state["buy"]:
            self._enter(close, state["atr_buffer"])

    def _bands(self) -> tuple[float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._macd.update_raw(close)
        self._atr.handle_bar(bar)
        bands = self._bands()
        if bands is None or not self._macd.initialized or not self._atr.initialized:
            return None
        _, lower = bands
        is_long = (
            self.portfolio.is_net_long(self.config.instrument_id)
            if self.portfolio is not None
            else False
        )
        if low <= lower:
            self._touched_lower_bb = True
        elif is_long:
            self._touched_lower_bb = False
        macd_line = self._macd.line
        prev_macd = self._macd.prev_line
        signal_line = float(self._macd.signal.value)
        delta = self._macd.delta
        prev_delta = self._macd.prev_delta
        expected_rebound = False
        if prev_macd is not None and prev_delta is not None:
            expected_rebound = macd_line > prev_macd and abs(macd_line - signal_line) < abs(
                prev_macd - signal_line,
            )
        buy_condition = (self._touched_lower_bb and macd_line > signal_line) or expected_rebound
        atr_buffer = float(self._atr.value) * float(self.config.atr_multiplier)
        if not trade:
            return None
        return {"buy": buy_condition and not is_long, "atr_buffer": atr_buffer}

    def _enter(self, close: float, atr_buffer: float) -> None:
        qty = self._qty(close)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._entry_price = close
        self._trailing_buffer = atr_buffer
        self._stop_price = close - atr_buffer
        self._touched_lower_bb = False

    def _reset_trade_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._trailing_buffer = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-macd-atr-rebound-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-macd-atr-rebound-long', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._macd.reset()
        self._atr.reset()
        self._touched_lower_bb = False
        self._reset_trade_state()
