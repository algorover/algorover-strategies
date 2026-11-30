from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderAtr:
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


STRATEGY_SLUG = "sma-macd-volume-atr-bracket"


class SmaMacdVolumeAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    short_ma_period: PositiveInt = 20
    long_ma_period: PositiveInt = 100
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    atr_period: PositiveInt = 14
    atr_stop_multiplier: PositiveFloat = 1.5
    take_profit_atr_multiplier: PositiveFloat = 6.0
    volume_ma_period: PositiveInt = 20
    volume_threshold: PositiveFloat = 1.5
    use_volume_filter: bool = True
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaMacdVolumeAtrBracket(Strategy):
    """SMA trend, MACD confirm, volume filter, and ATR bracket exits.

    FMZ index 5203 (Automated-Trading-Trend-Tracking-Dynamic-Risk-Management-Strategy.md).
    Long on bullish candle (close>open) with short SMA above long SMA, MACD above
    signal, and optional volume > 1.5x SMA(20); short mirror. Brackets at entry
    use ATR multiples 6.0 TP and 1.5 SL. Pine daily loss/drawdown guards omitted
    (portfolio-level). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. V3: managed
    capital-fraction sizing; latched reduce-only bracket exits rebuilt from the actual
    average entry after a restart.
    """

    def __init__(self, config: SmaMacdVolumeAtrBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if config.atr_stop_multiplier < 0.1:
            raise ValueError("atr_stop_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._short_ma = deque(maxlen=int(config.short_ma_period))
        self._long_ma = deque(maxlen=int(config.long_ma_period))
        self._volumes = deque(maxlen=int(config.volume_ma_period))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._atr = _WilderAtr(int(config.atr_period))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False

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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)

        bracket_exit = False
        if in_position and not self._exit_pending:
            if self._stop_price <= 0.0 and not self._restore_brackets(long=is_long):
                # Restart without bracket state that cannot be rebuilt: never hold unprotected.
                bracket_exit = True
            elif is_long:
                bracket_exit = low <= self._stop_price or high >= self._take_profit_price
            else:
                bracket_exit = high >= self._stop_price or low <= self._take_profit_price

        signals = self._advance(bar, trade=True)
        if self._exit_pending or bracket_exit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if signals is None or self._has_pending() or in_position:
            return

        close = bar.close.as_double()
        if signals["long"]:
            self._arm_brackets(close, long=True, atr=signals["atr"])
            self._enter(OrderSide.BUY, close)
        elif signals["short"]:
            self._arm_brackets(close, long=False, atr=signals["atr"])
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._short_ma.append(close)
        self._long_ma.append(close)
        self._volumes.append(volume)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        atr = self._atr.update(high, low, close)
        if (
            len(self._short_ma) < int(self.config.short_ma_period)
            or len(self._long_ma) < int(self.config.long_ma_period)
            or not self._macd_fast.initialized
            or not self._macd_slow.initialized
            or atr is None
        ):
            return None
        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None
        if len(self._volumes) < int(self.config.volume_ma_period):
            return None

        short_ma = sum(self._short_ma) / len(self._short_ma)
        long_ma = sum(self._long_ma) / len(self._long_ma)
        signal_line = float(self._macd_signal.value)
        vol_avg = sum(self._volumes) / len(self._volumes)
        volume_ok = (
            volume > vol_avg * float(self.config.volume_threshold)
            if self.config.use_volume_filter
            else True
        )
        uptrend = short_ma > long_ma
        downtrend = short_ma < long_ma
        bullish = close > open_
        bearish = close < open_
        long_sig = bullish and volume_ok and uptrend and macd_line > signal_line
        short_sig = bearish and volume_ok and downtrend and macd_line < signal_line
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig, "atr": atr}

    def _arm_brackets(self, price: float, *, long: bool, atr: float) -> None:
        tp_mult = float(self.config.take_profit_atr_multiplier)
        sl_mult = float(self.config.atr_stop_multiplier)
        if long:
            self._take_profit_price = price + atr * tp_mult
            self._stop_price = price - atr * sl_mult
        else:
            self._take_profit_price = price - atr * tp_mult
            self._stop_price = price + atr * sl_mult

    def _restore_brackets(self, *, long: bool) -> bool:
        """Rebuild missing brackets from the actual average entry price and current ATR."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        atr = self._atr.value
        if not positions or atr is None or atr <= 0.0:
            return False
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return False
        self._arm_brackets(entry, long=long, atr=float(atr))
        return self._stop_price > 0.0

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_brackets()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
        else:
            self._clear_brackets()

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
        self._short_ma.clear()
        self._long_ma.clear()
        self._volumes.clear()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._atr = _WilderAtr(int(self.config.atr_period))
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
