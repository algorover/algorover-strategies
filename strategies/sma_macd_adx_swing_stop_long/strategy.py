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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _WilderRma:
    """Pine ``ta.rma``: SMA-seed over ``length`` samples, then Wilder."""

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

    def reset(self) -> None:
        self.value = 0.0
        self._pending.clear()
        self._ready = False


STRATEGY_SLUG = "sma-macd-adx-swing-stop-long"


class SmaMacdAdxSwingStopLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_length: PositiveInt = 30
    macd_fast: PositiveInt = 9
    macd_slow: PositiveInt = 18
    macd_signal: PositiveInt = 9
    adx_di_length: PositiveInt = 14
    adx_length: PositiveInt = 14
    adx_threshold: PositiveFloat = 25.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class SmaMacdAdxSwingStopLong(Strategy):
    """SMA + MACD + ADX long with second swing-low stop when below SMA.

    FMZ index 3634 (Trend-Confirmation-Multi-Indicator-Dynamic-Stop-Loss-Strategy.md).
    Pine long when ``close > SMA(30)``, ``macdLine > signalLine`` and ``macdLine > 0``,
    ``ADX > 25``; ``strategy.exit`` stop at ``secondLastSwingLow`` when ``close < SMA``.
    Title mentions weekly charts; executable backtest header ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. V3: managed capital-fraction sizing replaces Pine default
    sizing and an always-on ``stop_loss_pct`` from the actual average entry is added.

    Changelog 2026-08-17: initial port.
    Changelog 2026-08-17: swing-low uses current bar (Pine ``isSwingLow`` /
    ``isSwingLow[1]`` then ``low[1]``); ADX RMA SMA-seeds like ``ta.dmi``.
    """

    def __init__(self, config: SmaMacdAdxSwingStopLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_equivalent_leverage is None or config.max_equivalent_leverage <= 0.0:
            raise ValueError("max_equivalent_leverage must be positive")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.sma_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._lows: deque[float] = deque(maxlen=6)
        di_len = int(config.adx_di_length)
        self._tr_rma = _WilderRma(di_len)
        self._plus_rma = _WilderRma(di_len)
        self._minus_rma = _WilderRma(di_len)
        self._adx_rma = _WilderRma(int(config.adx_length))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_close: float | None = None
        self._prev_swing_flag = False
        self._last_swing_low: float | None = None
        self._second_last_swing_low: float | None = None
        self._stop_price: float | None = None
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
        state = self._advance(bar, trade=True)

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        in_position = is_long or self.portfolio.is_net_short(trade_id)
        exit_now = in_position and (
            not is_long
            or self._stop_hit(high, low, is_long=True)
            or (self._stop_price is not None and low <= self._stop_price)
        )
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            is_long = False
        elif not is_long:
            self._clear_position_state()
        if state is None:
            return

        if state["long_signal"] and not is_long:
            if self._has_pending():
                return
            self._enter(OrderSide.BUY, close)
            if state["exit_arm"] and self._second_last_swing_low is not None:
                self._stop_price = self._second_last_swing_low
        elif state["exit_arm"] and is_long and self._second_last_swing_low is not None:
            self._stop_price = self._second_last_swing_low

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        self._clear_position_state()
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, checked on a completed bar."""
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close

        self._sma.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        macd_line = 0.0
        if self._macd_fast.initialized and self._macd_slow.initialized:
            macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
            self._macd_signal.update_raw(macd_line)
        adx_val = self._update_adx(high, low, close, prev_high, prev_low, prev_close)

        self._lows.append(low)
        swing_now = False
        if len(self._lows) >= 5:
            lows = list(self._lows)
            swing_now = (
                lows[-3] > lows[-2]
                and lows[-4] > lows[-2]
                and lows[-2] < lows[-1]
                and lows[-2] < lows[-5]
            )
        if trade and self._prev_swing_flag:
            self._second_last_swing_low = self._last_swing_low
            self._last_swing_low = list(self._lows)[-2] if len(self._lows) >= 2 else None
        self._prev_swing_flag = swing_now
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close

        if not self._sma.initialized or not self._macd_signal.initialized or adx_val is None:
            return None

        sma_val = float(self._sma.value)
        signal_val = float(self._macd_signal.value)
        long_signal = (
            trade
            and close > sma_val
            and macd_line > signal_val
            and macd_line > 0.0
            and adx_val > float(self.config.adx_threshold)
        )
        exit_arm = trade and close < sma_val and self._second_last_swing_low is not None
        return {"long_signal": long_signal, "exit_arm": exit_arm}

    def _update_adx(
        self,
        high: float,
        low: float,
        close: float,
        prev_high: float | None,
        prev_low: float | None,
        prev_close: float | None,
    ) -> float | None:
        if prev_high is None or prev_low is None or prev_close is None:
            return None
        up = high - prev_high
        down = prev_low - low
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        tr_v = self._tr_rma.update(tr)
        plus_v = self._plus_rma.update(plus_dm)
        minus_v = self._minus_rma.update(minus_dm)
        if tr_v is None or plus_v is None or minus_v is None or tr_v == 0.0:
            return None
        plus = 100.0 * plus_v / tr_v
        minus = 100.0 * minus_v / tr_v
        denom = plus + minus
        dx = 100.0 * abs(plus - minus) / (denom if denom else 1.0)
        return self._adx_rma.update(dx)

    def _clear_position_state(self) -> None:
        self._stop_price = None
        self._last_swing_low = None
        self._second_last_swing_low = None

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
        self._sma.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._lows.clear()
        self._tr_rma.reset()
        self._plus_rma.reset()
        self._minus_rma.reset()
        self._adx_rma.reset()
        self._prev_high = None
        self._prev_low = None
        self._prev_close = None
        self._prev_swing_flag = False
        self._last_swing_low = None
        self._second_last_swing_low = None
        self._stop_price = None
        self._exit_pending = False
