from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


class ConciseDynamicTrendStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 13
    band_length: PositiveInt = 34
    price_line_length: PositiveInt = 2
    trade_signal_length: PositiveInt = 7
    pac_length: PositiveInt = 5
    oversold_level: float = 22.0
    overbought_level: float = 78.0
    strength_level: PositiveInt = 2
    use_heikin_ashi: bool = False
    use_macd_filter: bool = False
    macd_fast_length: PositiveInt = 8
    macd_slow_length: PositiveInt = 16
    macd_signal_length: PositiveInt = 1
    trade_type: str = "BOTH"
    stop_loss_ticks: int = 0
    take_profit_ticks: int = 0
    warmup_days: PositiveInt = 8


class ConciseDynamicTrendStrategy(Strategy):
    """TDI and smoothed Price Action Channel trend strategy.

    FMZ 435165 evaluates completed two-hour bars. A signal is emitted when the
    current alert strength is enabled and differs from the previous bar's alert
    strength. Opposite signals reverse a BOTH-mode position. The source defaults
    disable MACD filtering, Heikin-Ashi calculations, stop loss, and take profit.
    """

    def __init__(self, config: ConciseDynamicTrendStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.oversold_level < config.overbought_level <= 100.0:
            raise ValueError("RSI levels must satisfy 0 <= oversold < overbought <= 100")
        if int(config.strength_level) not in (1, 2, 3):
            raise ValueError("strength_level must be 1, 2, or 3")
        if config.trade_type not in ("LONG", "SHORT", "BOTH", "NONE"):
            raise ValueError("trade_type must be LONG, SHORT, BOTH, or NONE")
        if config.stop_loss_ticks < 0 or config.take_profit_ticks < 0:
            raise ValueError("stop and target ticks must be non-negative")
        if config.stop_loss_ticks or config.take_profit_ticks:
            raise ValueError("non-zero stop and target ticks require native intrabar orders")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._previous_close: float | None = None
        self._gain_seed: list[float] = []
        self._loss_seed: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_band: deque[float] = deque(maxlen=int(config.band_length))
        self._rsi_price: deque[float] = deque(maxlen=int(config.price_line_length))
        self._rsi_trade: deque[float] = deque(maxlen=int(config.trade_signal_length))
        self._pac_high_seed: list[float] = []
        self._pac_low_seed: list[float] = []
        self._pac_high: float | None = None
        self._pac_low: float | None = None
        self._fast_seed: list[float] = []
        self._slow_seed: list[float] = []
        self._fast_ema: float | None = None
        self._slow_ema: float | None = None
        self._previous_macd: float | None = None
        self._previous_long_strength = 0
        self._previous_short_strength = 0
        self._ha_open: float | None = None
        self._ha_close: float | None = None
        self._target_side: OrderSide | None = None
        self._exit_requested = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_signal, short_signal = self._advance_bar(bar)
        if self.config.trade_type == "NONE":
            return
        if long_signal and self.config.trade_type != "SHORT":
            self._target_side = OrderSide.BUY
            self._exit_requested = False
        elif short_signal and self.config.trade_type != "LONG":
            self._target_side = OrderSide.SELL
            self._exit_requested = False
        elif (short_signal and self.config.trade_type == "LONG") or (
            long_signal and self.config.trade_type == "SHORT"
        ):
            # 单向模式的反向 alert 即使撞上在途单，也保留只平仓意图。
            self._target_side = None
            self._exit_requested = True
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pending = self._pending_orders()
        opposite_position = (self._target_side == OrderSide.BUY and is_short) or (
            self._target_side == OrderSide.SELL and is_long
        )
        for order in pending:
            if order.is_reduce_only:
                continue
            conflicts = self._exit_requested or opposite_position or (
                self._target_side is not None and order.side != self._target_side
            )
            if conflicts and not order.is_pending_cancel:
                self.cancel_order(order)
        if pending:
            return
        if self._exit_requested:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            else:
                self._exit_requested = False
            return
        self._rebalance(bar.close.as_double(), is_long=is_long, is_short=is_short)

    def _rebalance(self, price: float, *, is_long: bool, is_short: bool) -> None:
        """等待真实净仓平掉及在途单消失，再执行单根 alert 的反手开仓。"""
        side = self._target_side
        if side is None:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            self._target_side = None
            return
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        try:
            quantity = self._qty(price)
        except RuntimeError:
            # 暂时快照故障不消费 alert；下根 K 线按真实账户状态重试。
            return
        if quantity is None:
            self._target_side = None
            return
        self.submit_order(self.order_factory.market(
            instrument_id=self.config.instrument_id, order_side=side, quantity=quantity,
        ))
        self._target_side = None

    def _advance_bar(self, bar: Bar) -> tuple[bool, bool]:
        return self._advance_values(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _advance_values(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[bool, bool]:
        """Consume one completed OHLC bar and return ``(long, short)`` signals."""
        if self.config.use_heikin_ashi:
            open_, high, low, close = self._heikin_ashi(open_, high, low, close)

        rsi = self._update_rsi(close)
        pac_high, pac_low = self._update_pac(high, low)
        macd = self._update_macd(close)
        previous_macd = self._previous_macd
        if macd is not None:
            self._previous_macd = macd
        if rsi is None or pac_high is None or pac_low is None:
            return False, False

        self._rsi_band.append(rsi)
        self._rsi_price.append(rsi)
        self._rsi_trade.append(rsi)
        if (
            len(self._rsi_band) < int(self.config.band_length)
            or len(self._rsi_price) < int(self.config.price_line_length)
            or len(self._rsi_trade) < int(self.config.trade_signal_length)
        ):
            return False, False

        middle = sum(self._rsi_band) / len(self._rsi_band)
        price_line = sum(self._rsi_price) / len(self._rsi_price)
        trade_line = sum(self._rsi_trade) / len(self._rsi_trade)
        macd_green = macd is not None and (
            (macd > 0.0 and previous_macd is not None and macd > previous_macd)
            or (macd <= 0.0 and not (previous_macd is not None and macd < previous_macd))
        )
        macd_red = macd is not None and not macd_green

        inside_levels = (
            price_line < float(self.config.overbought_level)
            and price_line > float(self.config.oversold_level)
        )
        long_strength = 0
        if (
            (not self.config.use_macd_filter or macd_green)
            and price_line > trade_line
            and inside_levels
            and high > pac_high
            and close > open_
        ):
            if trade_line > middle:
                long_strength = 1
            elif price_line > middle and trade_line < middle:
                long_strength = 2
            elif price_line < middle and trade_line < middle:
                long_strength = 3

        short_strength = 0
        if (
            (not self.config.use_macd_filter or macd_red)
            and price_line < trade_line
            and inside_levels
            and low < pac_low
            and close < open_
        ):
            if trade_line < middle:
                short_strength = 1
            elif price_line < middle and trade_line > middle:
                short_strength = 2
            elif price_line > middle and trade_line > middle:
                short_strength = 3

        long_signal = self._is_new_alert(
            long_strength,
            self._previous_long_strength,
            int(self.config.strength_level),
        )
        short_signal = self._is_new_alert(
            short_strength,
            self._previous_short_strength,
            int(self.config.strength_level),
        )
        self._previous_long_strength = long_strength
        self._previous_short_strength = short_strength
        return long_signal, short_signal

    @staticmethod
    def _is_new_alert(current: int, previous: int, enabled_strength: int) -> bool:
        """Match Pine's first-or-changed alert strength condition."""
        return current > 0 and current != previous and current <= enabled_strength

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        length = int(self.config.rsi_length)
        if self._average_gain is None or self._average_loss is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) < length:
                return None
            self._average_gain = sum(self._gain_seed) / length
            self._average_loss = sum(self._loss_seed) / length
        else:
            self._average_gain = (self._average_gain * (length - 1) + gain) / length
            self._average_loss = (self._average_loss * (length - 1) + loss) / length
        if self._average_loss == 0.0:
            return 100.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _update_pac(self, high: float, low: float) -> tuple[float | None, float | None]:
        length = int(self.config.pac_length)
        if self._pac_high is None or self._pac_low is None:
            self._pac_high_seed.append(high)
            self._pac_low_seed.append(low)
            if len(self._pac_high_seed) < length:
                return None, None
            self._pac_high = sum(self._pac_high_seed) / length
            self._pac_low = sum(self._pac_low_seed) / length
        else:
            self._pac_high = (self._pac_high * (length - 1) + high) / length
            self._pac_low = (self._pac_low * (length - 1) + low) / length
        return self._pac_high, self._pac_low

    def _update_macd(self, close: float) -> float | None:
        self._fast_ema = self._update_ema(
            close,
            int(self.config.macd_fast_length),
            self._fast_seed,
            self._fast_ema,
        )
        self._slow_ema = self._update_ema(
            close,
            int(self.config.macd_slow_length),
            self._slow_seed,
            self._slow_ema,
        )
        if self._fast_ema is None or self._slow_ema is None:
            return None
        return self._fast_ema - self._slow_ema

    @staticmethod
    def _update_ema(
        value: float,
        length: int,
        seed: list[float],
        current: float | None,
    ) -> float | None:
        if current is None:
            seed.append(value)
            if len(seed) < length:
                return None
            return sum(seed) / length
        alpha = 2.0 / (length + 1.0)
        return alpha * value + (1.0 - alpha) * current

    def _heikin_ashi(
        self,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> tuple[float, float, float, float]:
        ha_close = (open_ + high + low + close) / 4.0
        if self._ha_open is None or self._ha_close is None:
            ha_open = (open_ + close) / 2.0
        else:
            ha_open = (self._ha_open + self._ha_close) / 2.0
        ha_high = max(high, ha_open, ha_close)
        ha_low = min(low, ha_open, ha_close)
        self._ha_open = ha_open
        self._ha_close = ha_close
        return ha_open, ha_high, ha_low, ha_close

    def _pending_orders(self) -> list:
        opened = self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        inflight = self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        return list({id(order): order for order in (*opened, *inflight)}.values())

    def _has_pending(self) -> bool:
        return bool(self._pending_orders())

    def _qty(self, price: float):
        """按当前权益、已持仓与预留订单统一审计并取整。"""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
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
            emit_order_sizing_rejection(
                strategy_slug="concise-dynamic-trend-strategy", error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="concise-dynamic-trend-strategy", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._previous_close = None
        self._gain_seed.clear()
        self._loss_seed.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi_band.clear()
        self._rsi_price.clear()
        self._rsi_trade.clear()
        self._pac_high_seed.clear()
        self._pac_low_seed.clear()
        self._pac_high = None
        self._pac_low = None
        self._fast_seed.clear()
        self._slow_seed.clear()
        self._fast_ema = None
        self._slow_ema = None
        self._previous_macd = None
        self._previous_long_strength = 0
        self._previous_short_strength = 0
        self._ha_open = None
        self._ha_close = None
        self._target_side = None
        self._exit_requested = False
