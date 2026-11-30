from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError,
    capital_fraction_decision,
    round_order_quantity,
    validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved,
    emit_order_sizing_rejection,
)
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineEma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._alpha = 2.0 / (length + 1.0)
        self._pending: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, src: float) -> float | None:
        if self.value is None:
            self._pending.append(src)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            self._pending.clear()
            return self.value
        self.value = self._alpha * src + (1.0 - self._alpha) * self.value
        return self.value

    def reset(self) -> None:
        self._pending.clear()
        self.value = None


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 50.0
        self.initialized = False

    def update(self, src: float) -> None:
        if self._prev is None:
            self._prev = src
            return
        change = src - self._prev
        self._prev = src
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._count += 1
        if self._count <= self._period:
            self._up += gain
            self._down += loss
            if self._count == self._period:
                self._up /= self._period
                self._down /= self._period
                self.initialized = True
                self._set_value()
            return
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 100.0
        elif self._up == 0.0:
            self.value = 0.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + self._up / self._down)

    def reset(self) -> None:
        self._up = 0.0
        self._down = 0.0
        self._prev = None
        self._count = 0
        self.value = 50.0
        self.initialized = False


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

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


class BbRsiEmaVolConfirmBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 40
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 28
    rsi_midline: PositiveFloat = 50.0
    risk_reward_ratio: PositiveFloat = 1.5
    atr_length: PositiveInt = 28
    atr_multiplier: PositiveFloat = 1.5
    volume_filter: bool = True
    volume_sma_length: PositiveInt = 40
    trend_filter_length: PositiveInt = 400
    confirm_candles: PositiveInt = 4
    upper_break_mult: PositiveFloat = 1.01
    lower_break_mult: PositiveFloat = 0.99
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiEmaVolConfirmBracketFlip(Strategy):
    """Confirmed BB breakout with RSI, EMA200 and volume filters plus ATR bracket.

    FMZ index 4503 (布林带趋势突破增强型量化策略结合指标动量过滤系统-Enhanced-
    Bollinger-Breakout-Quantitative-Strategy-with-Momentum-Filter-Integration-System.md).
    Long when ``close > upper * 1.01``, RSI above midline, optional volume > SMA20,
    close above EMA200, and that raw condition holds for ``confirm_candles`` bars.
    Short is the symmetric lower-band / RSI / bearish EMA path. Stop and take
    profit use ATR × multiplier and risk/reward.     Source ``period: 2d`` (Binance unsupported) → ``1-DAY-LAST-EXTERNAL``;
    bar-count lengths rescaled ×2 (2880m→1440m) to preserve lookback windows.
    EMA400 does not initialize inside the 90-day daily window.

    Changelog 2026-08-19: rescale BB/RSI/ATR/volume/EMA/confirm lengths after
    2d→1d TF remap.
    """

    def __init__(self, config: BbRsiEmaVolConfirmBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_sma_length))
        lookback = int(config.confirm_candles)
        self._long_raw: deque[bool] = deque(maxlen=lookback)
        self._short_raw: deque[bool] = deque(maxlen=lookback)
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._ema = _PineEma(int(config.trend_filter_length))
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
        if self._real_loss_exit(bar.close.as_double()):
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if is_long or is_short:
            if self._bracket_hit(long=is_long, high=high, low=low):
                self.close_all_positions(trade_id, reduce_only=True)
                self._clear_brackets()
                is_long = is_short = False
        atr = float(self._atr.value) if self._atr.value is not None else 0.0
        stop_dist = float(self.config.atr_multiplier) * atr
        take_dist = float(self.config.atr_multiplier) * float(self.config.risk_reward_ratio) * atr
        if long_sig and self.config.allow_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if not is_long and not self._has_pending():
                self._enter(OrderSide.BUY, close)
                is_long = True
            if is_long:
                self._stop_price = close - stop_dist
                self._take_profit_price = close + take_dist
        if short_sig and self.config.allow_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if not is_short and not self._has_pending():
                self._enter(OrderSide.SELL, close)
                is_short = True
            if is_short:
                self._stop_price = close + stop_dist
                self._take_profit_price = close - take_dist

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._rsi.update(close)
        self._atr.update(high, low, close)
        self._ema.update(close)
        bb_len = int(self.config.bb_length)
        vol_len = int(self.config.volume_sma_length)
        lookback = int(self.config.confirm_candles)
        if (
            len(self._closes) < bb_len
            or not self._rsi.initialized
            or not self._atr.initialized
            or not self._ema.initialized
            or len(self._volumes) < vol_len
        ):
            return None
        window = list(self._closes)
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev
        vol_ok = (not self.config.volume_filter) or volume > (sum(self._volumes) / vol_len)
        ema_trend = float(self._ema.value)
        rsi_val = self._rsi.value
        midline = float(self.config.rsi_midline)
        long_raw = (
            close > upper * float(self.config.upper_break_mult)
            and rsi_val > midline
            and vol_ok
            and close > ema_trend
        )
        short_raw = (
            close < lower * float(self.config.lower_break_mult)
            and rsi_val < midline
            and vol_ok
            and close < ema_trend
        )
        self._long_raw.append(long_raw)
        self._short_raw.append(short_raw)
        if not trade:
            return False, False
        long_sig = len(self._long_raw) >= lookback and all(self._long_raw)
        short_sig = len(self._short_raw) >= lookback and all(self._short_raw)
        return long_sig, short_sig

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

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

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                strategy_slug="bb-rsi-ema-vol-confirm-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-ema-vol-confirm-bracket-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._volumes.clear()
        self._long_raw.clear()
        self._short_raw.clear()
        self._rsi.reset()
        self._atr.reset()
        self._ema.reset()
        self._clear_brackets()
