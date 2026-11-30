from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "psar-ema-rsi-atr-bracket-flip"

def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _ParabolicSar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self._start = start
        self._increment = increment
        self._maximum = maximum
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self.value: float | None = None
        self._extreme = 0.0
        self._acceleration = start
        self._below = True

    def update(self, high: float, low: float, close: float) -> float | None:
        if not self._closes:
            self._remember(high, low, close)
            return None
        if self.value is None:
            self._below = close > self._closes[-1]
            self._extreme = high if self._below else low
            self.value = self._lows[-1] if self._below else self._highs[-1]
            self._acceleration = self._start
        sar = self.value + self._acceleration * (self._extreme - self.value)
        if self._below:
            if sar > low:
                self._below = False
                sar = self._extreme
                self._extreme = low
                self._acceleration = self._start
            else:
                if high > self._extreme:
                    self._extreme = high
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = min(sar, *self._lows[-2:])
        else:
            if sar < high:
                self._below = True
                sar = self._extreme
                self._extreme = high
                self._acceleration = self._start
            else:
                if low < self._extreme:
                    self._extreme = low
                    self._acceleration = min(self._acceleration + self._increment, self._maximum)
                sar = max(sar, *self._highs[-2:])
        self.value = sar
        self._remember(high, low, close)
        return sar

    def _remember(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) > 2:
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self.value = None
        self._extreme = 0.0
        self._acceleration = self._start
        self._below = True


def _wilder_rsi(closes: deque[float], length: int) -> float | None:
    if len(closes) < length + 1:
        return None
    gains = 0.0
    losses = 0.0
    seq = list(closes)[-length - 1 :]
    for i in range(1, len(seq)):
        delta = seq[i] - seq[i - 1]
        if delta >= 0:
            gains += delta
        else:
            losses -= delta
    if losses == 0.0:
        return 100.0
    rs = gains / losses
    return 100.0 - 100.0 / (1.0 + rs)


class PsarEmaRsiAtrBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sar_start: PositiveFloat = 0.02
    sar_increment: PositiveFloat = 0.02
    sar_maximum: PositiveFloat = 0.2
    ema_length: PositiveInt = 50
    rsi_length: PositiveInt = 14
    long_rsi_min: PositiveFloat = 40.0
    short_rsi_max: PositiveFloat = 60.0
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.3
    take_profit_pct: PositiveFloat = 0.7
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class PsarEmaRsiAtrBracketFlip(Strategy):
    """PSAR cross with EMA50/RSI filters and ATR stop plus fixed TP.

    FMZ index 5263 (Adaptive-Trend-Following-with-Dynamic-Risk-Control-Strategy.md).
    Long on close cross above SAR with close above EMA50 and RSI>40 when flat; short
    symmetric with RSI<60. Brackets: ATR×1.3 stop and 0.7% take-profit refreshed
    each bar from current close. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Wilder RSI 0–100 scale.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; entries happen only when flat. The source ATR stop and take
    profit are re-anchored to the close every bar, so the added ``stop_loss_pct`` loss exit
    (not in the source) closes when a completed bar breaches the percentage from the actual
    average entry price. Every exit cancels open orders and latches reduce-only closes until
    flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit and
    exit latch.
    """

    def __init__(self, config: PsarEmaRsiAtrBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sar = _ParabolicSar(
            float(config.sar_start),
            float(config.sar_increment),
            float(config.sar_maximum),
        )
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.rsi_length) + 2)
        self._prev_close: float | None = None
        self._prev_sar: float | None = None
        self._take_profit: float | None = None
        self._stop_price: float | None = None
        self._exit_pending = False
        self._deferred_entry = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if long_sig is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        exit_now = self._exit_pending
        if in_position and not exit_now:
            exit_now = self._stop_hit(high, low, is_long=is_long)
            if not exit_now and self._take_profit is not None and self._stop_price is not None:
                if is_long:
                    exit_now = high >= self._take_profit or low <= self._stop_price
                else:
                    exit_now = low <= self._take_profit or high >= self._stop_price
        if exit_now:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if self._has_pending():
            return

        if long_sig and not is_long and not is_short:
            self._open(OrderSide.BUY, close)
        elif short_sig and not is_short and not is_long:
            self._open(OrderSide.SELL, close)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._take_profit = None
        self._stop_price = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool | None, bool | None]:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_sar = self._prev_sar
        sar = self._sar.update(high, low, close)
        self._ema.update_raw(close)
        self._atr.update_raw(high, low, close)
        self._closes.append(close)

        if sar is None or not self._sar.initialized or not self._ema.initialized or not self._atr.initialized:
            self._prev_close = close
            self._prev_sar = sar
            return None, None

        rsi = _wilder_rsi(self._closes, int(self.config.rsi_length))
        if rsi is None:
            self._prev_close = close
            self._prev_sar = sar
            return None, None

        tp_ratio = float(self.config.take_profit_pct) / 100.0
        atr_stop = self._atr.value * float(self.config.atr_multiplier)
        self._take_profit = close * (1.0 + tp_ratio)
        self._stop_price = close - atr_stop
        short_tp = close * (1.0 - tp_ratio)
        short_stop = close + atr_stop

        long_sig = False
        short_sig = False
        if prev_close is not None and prev_sar is not None:
            long_sig = (
                _crossed_over(prev_close, prev_sar, close, sar)
                and close > self._ema.value
                and rsi > float(self.config.long_rsi_min)
            )
            short_sig = (
                _crossed_under(prev_close, prev_sar, close, sar)
                and close < self._ema.value
                and rsi < float(self.config.short_rsi_max)
            )

        self._prev_close = close
        self._prev_sar = sar
        if not trade:
            return False, False

        if self.portfolio is not None:
            if self.portfolio.is_net_short(self.config.instrument_id):
                self._take_profit = short_tp
                self._stop_price = short_stop
            elif self.portfolio.is_net_long(self.config.instrument_id):
                self._take_profit = close * (1.0 + tp_ratio)
                self._stop_price = close - atr_stop

        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        atr_stop = self._atr.value * float(self.config.atr_multiplier)
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        if side == OrderSide.BUY:
            self._take_profit = price * (1.0 + tp_ratio)
            self._stop_price = price - atr_stop
        else:
            self._take_profit = price * (1.0 - tp_ratio)
            self._stop_price = price + atr_stop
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sar.reset()
        self._ema.reset()
        self._atr.reset()
        self._closes.clear()
        self._prev_close = None
        self._prev_sar = None
        self._take_profit = None
        self._stop_price = None
        self._exit_pending = False
