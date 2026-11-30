from __future__ import annotations

from collections import deque
from datetime import date
from datetime import datetime
from datetime import timedelta
from datetime import timezone
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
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

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    @property
    def signal_line(self) -> float:
        return float(self.signal.value)

    def update_raw(self, close: float) -> None:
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


def _bar_utc_date(bar: Bar) -> date:
    return datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc).date()


class BbMacdVolumeBounceBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    vol_avg_period: PositiveInt = 20
    vol_factor: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    max_trades_per_day: PositiveInt = 5
    warmup_days: PositiveInt = 30


class BbMacdVolumeBounceBracket(Strategy):
    """Bollinger bounce entries with MACD and volume filters plus percent brackets.

    FMZ index 3328 (基于布林带和MACD指标的高频交易策略分析系统-High-Frequency-Trading-
    Strategy-Analysis-System-Based-on-Bollinger-Bands-and-MACD-Indicators.md). Long when
    prior close was below the current lower band and current close crosses back above it
    with MACD line above signal and volume at least ``vol_factor`` times its SMA; short is
    symmetric on the upper band. Brackets refresh each bar at 2% stop / 4% take-profit
    from average entry. Daily entry cap of five trades. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Changelog (logic review): bounce filter compares ``close[1]`` to the current bar's
    band (``lowerBB`` / ``upperBB``), not the previous bar's band values.
    """

    def __init__(self, config: BbMacdVolumeBounceBracketConfig) -> None:
        super().__init__(config)
        if config.macd_fast >= config.macd_slow:
            raise ValueError("macd_fast must be less than macd_slow")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._closes: deque[float] = deque(maxlen=int(config.bb_period))
        self._volumes: deque[float] = deque(maxlen=int(config.vol_avg_period))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._session_date: date | None = None
        self._trades_today = 0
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
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._refresh_brackets(bar, close)
            return
        if self._trades_today >= int(self.config.max_trades_per_day):
            return
        if long_sig:
            self._enter(OrderSide.BUY, close)
            self._trades_today += 1
        elif short_sig:
            self._enter(OrderSide.SELL, close)
            self._trades_today += 1

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_period)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.bb_std) * sqrt(var)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, trade: bool) -> tuple[bool, bool] | None:
        bar_date = _bar_utc_date(bar)
        if self._session_date != bar_date:
            self._session_date = bar_date
            self._trades_today = 0

        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._macd.update_raw(close)
        bands = self._bands()
        long_sig = short_sig = False
        if (
            trade
            and bands is not None
            and self._macd.initialized
            and len(self._volumes) >= int(self.config.vol_avg_period)
            and self._prev_close is not None
            and self._prev_lower is not None
            and self._prev_upper is not None
        ):
            _, upper, lower = bands
            vol_avg = sum(self._volumes) / len(self._volumes)
            volume_ok = volume >= float(self.config.vol_factor) * vol_avg
            macd_line = self._macd.line
            signal_line = self._macd.signal_line
            long_sig = (
                self._prev_close < lower
                and close > lower
                and macd_line > signal_line
                and volume_ok
            )
            short_sig = (
                self._prev_close > upper
                and close < upper
                and macd_line < signal_line
                and volume_ok
            )
        if bands is not None:
            _, upper, lower = bands
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
        if bands is None or not self._macd.initialized:
            return None
        if not trade:
            return None
        return long_sig, short_sig

    def _refresh_brackets(self, bar: Bar, close: float) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        sl_ratio = float(self.config.stop_loss_pct) / 100.0
        tp_ratio = float(self.config.take_profit_pct) / 100.0
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._stop_price = entry * (1.0 - sl_ratio)
            self._take_profit_price = entry * (1.0 + tp_ratio)
            if close <= self._stop_price or close >= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0
        elif self.portfolio.is_net_short(self.config.instrument_id):
            self._stop_price = entry * (1.0 + sl_ratio)
            self._take_profit_price = entry * (1.0 - tp_ratio)
            if close >= self._stop_price or close <= self._take_profit_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = self._take_profit_price = 0.0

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
            emit_order_sizing_rejection(strategy_slug='bb-macd-volume-bounce-bracket', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-macd-volume-bounce-bracket', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._macd.reset()
        self._closes.clear()
        self._volumes.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._session_date = None
        self._trades_today = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
