from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


STRATEGY_SLUG = "sar-sma-dmi-macd-profit-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _Psar:
    def __init__(self, start: float, increment: float, maximum: float) -> None:
        self.start = start
        self.increment = increment
        self.maximum = maximum
        self.uptrend = True
        self.ep = 0.0
        self.sar = 0.0
        self.af = start
        self.next_bar_sar = 0.0
        self._bar_index = -1
        self._initialized = False

    def update_bar(
        self,
        high: float,
        low: float,
        close: float,
        prev_high: float,
        prev_low: float,
        prev_close: float,
        prev_prev_high: float | None = None,
        prev_prev_low: float | None = None,
    ) -> None:
        self._bar_index += 1
        if self._bar_index == 0:
            return
        if self._bar_index == 1:
            if close > prev_close:
                self.uptrend = True
                self.ep = high
                prev_sar = prev_low
                prev_ep = high
            else:
                self.uptrend = False
                self.ep = low
                prev_sar = prev_high
                prev_ep = low
            self.sar = prev_sar + self.start * (prev_ep - prev_sar)
            self._initialized = True
        else:
            self.sar = self.next_bar_sar
            first_trend_bar = False
            if self.uptrend:
                if self.sar > low:
                    first_trend_bar = True
                    self.uptrend = False
                    self.sar = max(self.ep, high)
                    self.ep = low
                    self.af = self.start
            else:
                if self.sar < high:
                    first_trend_bar = True
                    self.uptrend = True
                    self.sar = min(self.ep, low)
                    self.ep = high
                    self.af = self.start
            if not first_trend_bar:
                if self.uptrend:
                    if high > self.ep:
                        self.ep = high
                        self.af = min(self.af + self.increment, self.maximum)
                elif low < self.ep:
                    self.ep = low
                    self.af = min(self.af + self.increment, self.maximum)
            if self.uptrend:
                self.sar = min(self.sar, prev_low)
                if prev_prev_low is not None:
                    self.sar = min(self.sar, prev_prev_low)
            else:
                self.sar = max(self.sar, prev_high)
                if prev_prev_high is not None:
                    self.sar = max(self.sar, prev_prev_high)
        self.next_bar_sar = self.sar + self.af * (self.ep - self.sar)

    @property
    def initialized(self) -> bool:
        return self._initialized


class _WilderRma:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value = 0.0
        self._pending: list[float] = []
        self._ready = False

    def update(self, src: float) -> float | None:
        if not self._ready:
            self._pending.append(src)
            if len(self._pending) < self.length:
                return None
            self.value = sum(self._pending) / self.length
            self._pending.clear()
            self._ready = True
            return self.value
        self.value = ((self.length - 1) * self.value + src) / self.length
        return self.value


class _Dmi:
    def __init__(self, length: int, smooth: int) -> None:
        self._tr = _WilderRma(length)
        self._plus = _WilderRma(length)
        self._minus = _WilderRma(length)
        self._adx = _WilderRma(smooth)
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self.plus_di = 0.0
        self.minus_di = 0.0
        self._initialized = False

    def update(self, high: float, low: float, close: float) -> None:
        if self._prev_high is None:
            self._prev_high, self._prev_low, self._prev_close = high, low, close
            return
        up = high - self._prev_high
        down = self._prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - self._prev_close), abs(low - self._prev_close))
        trur = self._tr.update(tr)
        plus_r = self._plus.update(plus_dm)
        minus_r = self._minus.update(minus_dm)
        self._prev_high, self._prev_low, self._prev_close = high, low, close
        if trur is None or plus_r is None or minus_r is None:
            return
        self.plus_di = 0.0 if trur == 0.0 else 100.0 * plus_r / trur
        self.minus_di = 0.0 if trur == 0.0 else 100.0 * minus_r / trur
        denom = self.plus_di + self.minus_di
        dx = abs(self.plus_di - self.minus_di) / (1.0 if denom == 0.0 else denom)
        adx_r = self._adx.update(dx)
        if adx_r is None:
            return
        self._initialized = True

    @property
    def initialized(self) -> bool:
        return self._initialized


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self._prev_line = 0.0
        self._prev_signal = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> None:
        self._prev_line = self.line
        self._prev_signal = float(self.signal.value) if self.signal.initialized else 0.0
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return
        self.line = float(self.fast.value) - float(self.slow.value)
        self.signal.update_raw(self.line)

    def bearish_cross(self) -> bool:
        if not self.initialized:
            return False
        sig = float(self.signal.value)
        return _crossed_under(self._prev_line, self._prev_signal, self.line, sig)


class SarSmaDmiMacdProfitLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    psar_start: PositiveFloat = 0.02
    psar_increment: PositiveFloat = 0.02
    psar_maximum: PositiveFloat = 0.2
    sma_length: PositiveInt = 50
    dmi_length: PositiveInt = 14
    adx_smoothing: PositiveInt = 14
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    target_profit_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 90
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SarSmaDmiMacdProfitLong(Strategy):
    """SAR cross with SMA trend, DMI filter, percent target and MACD exit.

    FMZ index 4289 (Multi-Indicator-Trend-Following-Strategy-with-Profit-Optimization.md).
    Long on ``crossover(close, sar)`` with close above SMA(50) and DI+ above DI-.
    Exit at ``target_profit_pct`` gain or MACD bearish cross. Source ``period: 1d``
    on ``1-DAY-LAST-EXTERNAL``. ``notional_fraction`` replaces Pine sizing.
    2026-08-19: MACD exit uses EMA ``ta.macd`` semantics (was SMA-based).

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source has no loss exit, so V3 adds ``stop_loss_pct`` from
    the actual average entry checked on completed bars (also after a restart); a net
    position without a strategy position record is closed. Risk exits cancel open orders
    and latch reduce-only closes until actually flat with nothing pending (no entry on
    that path).
    The entry state (profit target base, in-position flag) is recorded only when an
    order is actually submitted, and is rebuilt from the actual average entry after a
    restart so the target and MACD exits keep working.
    """

    def __init__(self, config: SarSmaDmiMacdProfitLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._psar = _Psar(config.psar_start, config.psar_increment, config.psar_maximum)
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._dmi = _Dmi(int(config.dmi_length), int(config.adx_smoothing))
        self._macd = _Macd(
            int(config.macd_fast),
            int(config.macd_slow),
            int(config.macd_signal),
        )
        self._prev_close: float | None = None
        self._prev_sar: float | None = None
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_prev_high: float | None = None
        self._prev_prev_low: float | None = None
        self._buy_price = 0.0
        self._in_position = False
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
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        risk_hit = is_long and self._risk_exit_hit(bar.low.as_double())
        if is_long and not risk_hit and not self._in_position and not self._exit_pending:
            # Restart with a recorded position: rebuild the entry state from the actual fill.
            positions = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
            self._buy_price = float(positions[0].avg_px_open)
            self._in_position = True
        elif not is_long and self._in_position and not self._has_pending():
            # The recorded entry never filled (e.g. denied by the Runtime gate): forget it.
            self._in_position = False
            self._buy_price = 0.0
        signals = self._advance(bar, trade=True)
        if self._exit_pending or risk_hit:
            self._in_position = False
            self._buy_price = 0.0
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None:
            return
        buy_sig, sell_sig = signals
        if sell_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            self._in_position = False
            self._buy_price = 0.0
            is_long = False
        if buy_sig and not is_long and not self._has_pending():
            if self._enter(OrderSide.BUY, bar.close.as_double()):
                self._buy_price = bar.close.as_double()
                self._in_position = True

    def _risk_exit_hit(self, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        return low * 100.0 <= entry * (100.0 - float(self.config.stop_loss_pct))

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_sar = self._prev_sar
        if prev_close is not None and self._prev_high is not None and self._prev_low is not None:
            self._psar.update_bar(
                high,
                low,
                close,
                self._prev_high,
                self._prev_low,
                prev_close,
                self._prev_prev_high,
                self._prev_prev_low,
            )
        self._sma.update_raw(close)
        self._dmi.update(high, low, close)
        self._macd.update_raw(close)
        if not (
            self._psar.initialized
            and self._sma.initialized
            and self._dmi.initialized
            and self._macd.initialized
            and prev_close is not None
        ):
            self._roll_ohlc(high, low, close)
            if self._psar.initialized:
                self._prev_sar = self._psar.sar
            return None
        sar_val = self._psar.sar
        sma_val = float(self._sma.value)
        buy_sig = False
        if prev_sar is not None:
            buy_sig = (
                _crossed_over(prev_close, prev_sar, close, sar_val)
                and close > sma_val
                and self._dmi.plus_di > self._dmi.minus_di
                and not self._in_position
            )
        target = (
            self._buy_price * (1.0 + float(self.config.target_profit_pct) / 100.0)
            if self._buy_price > 0.0
            else 0.0
        )
        sell_sig = self._in_position and (
            (target > 0.0 and close >= target) or self._macd.bearish_cross()
        )
        self._roll_ohlc(high, low, close)
        if prev_sar is not None or self._psar.initialized:
            self._prev_sar = sar_val
        return buy_sig, sell_sig

    def _roll_ohlc(self, high: float, low: float, close: float) -> None:
        self._prev_prev_high = self._prev_high
        self._prev_prev_low = self._prev_low
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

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
        self._prev_close = self._prev_sar = None
        self._prev_high = self._prev_low = None
        self._prev_prev_high = self._prev_prev_low = None
        self._buy_price = 0.0
        self._in_position = False
        self._exit_pending = False
