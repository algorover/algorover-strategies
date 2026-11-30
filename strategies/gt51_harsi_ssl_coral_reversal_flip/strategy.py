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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


class _WilderRsi:
    def __init__(self, period: int) -> None:
        self._period = period
        self._up = 0.0
        self._down = 0.0
        self._prev: float | None = None
        self._count = 0
        self.value = 0.0
        self.initialized = False

    def zrsi(self, src: float) -> float:
        if self._prev is None:
            self._prev = src
            return 0.0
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
            return self.value
        self._up = (self._up * (self._period - 1) + gain) / self._period
        self._down = (self._down * (self._period - 1) + loss) / self._period
        self.initialized = True
        self._set_value()
        return self.value

    def _set_value(self) -> None:
        if self._down == 0.0:
            self.value = 50.0
        elif self._up == 0.0:
            self.value = -50.0
        else:
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs) - 50.0


class _Harsi:
    def __init__(self, length: int, smoothing: int) -> None:
        self._rsi_close = _WilderRsi(length)
        self._rsi_high = _WilderRsi(length)
        self._rsi_low = _WilderRsi(length)
        self._smoothing = smoothing
        self._open: float | None = None
        self._prev_close_zrsi: float | None = None
        self._o_hist: deque[float] = deque(maxlen=32)
        self._c_hist: deque[float] = deque(maxlen=32)

    @property
    def initialized(self) -> bool:
        return self._rsi_close.initialized

    def update(self, high: float, low: float, close: float) -> tuple[float, float]:
        close_rsi = self._rsi_close.zrsi(close)
        high_rsi = self._rsi_high.zrsi(high)
        low_rsi = self._rsi_low.zrsi(low)
        if not self._rsi_close.initialized:
            return 0.0, 0.0
        open_rsi = (
            self._prev_close_zrsi if self._prev_close_zrsi is not None else close_rsi
        )
        hi = max(high_rsi, low_rsi)
        lo = min(high_rsi, low_rsi)
        ha_close = (open_rsi + hi + lo + close_rsi) / 4.0
        if self._open is None or len(self._o_hist) < self._smoothing:
            ha_open = (open_rsi + close_rsi) / 2.0
        else:
            ha_open = ((self._open * self._smoothing) + self._c_hist[0]) / (
                self._smoothing + 1
            )
        self._open = ha_open
        self._prev_close_zrsi = close_rsi
        self._o_hist.appendleft(ha_open)
        self._c_hist.appendleft(ha_close)
        return ha_open, ha_close

    def buy_now(self) -> bool:
        if len(self._c_hist) < 2 or len(self._o_hist) < 2:
            return False
        c0, c1 = self._c_hist[0], self._c_hist[1]
        o0, o1 = self._o_hist[0], self._o_hist[1]
        return c0 > o0 and c1 < o1 and c0 > c1

    def sell_now(self) -> bool:
        if len(self._c_hist) < 2 or len(self._o_hist) < 2:
            return False
        c0, c1 = self._c_hist[0], self._c_hist[1]
        o0, o1 = self._o_hist[0], self._o_hist[1]
        return c0 < o0 and c1 > o1

    def buy_lookback(self, back: int) -> bool:
        for offset in range(back):
            if offset + 1 >= len(self._c_hist):
                break
            c0, c1 = self._c_hist[offset], self._c_hist[offset + 1]
            o0, o1 = self._o_hist[offset], self._o_hist[offset + 1]
            if c0 > o0 and c1 < o1 and c0 > c1:
                return True
        return False

    def sell_lookback(self, back: int) -> bool:
        for offset in range(back):
            if offset + 1 >= len(self._c_hist):
                break
            c0, c1 = self._c_hist[offset], self._c_hist[offset + 1]
            o0, o1 = self._o_hist[offset], self._o_hist[offset + 1]
            if c0 < o0 and c1 > o1:
                return True
        return False


class _Ssl:
    def __init__(self, period: int) -> None:
        self._period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self._hlv = 0
        self._up_hist: deque[float] = deque(maxlen=32)
        self._down_hist: deque[float] = deque(maxlen=32)

    def update(self, high: float, low: float, close: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) < self._period:
            return
        sma_high = sum(self._highs) / self._period
        sma_low = sum(self._lows) / self._period
        if close > sma_high:
            self._hlv = 1
        elif close < sma_low:
            self._hlv = -1
        if self._hlv < 0:
            ssl_down, ssl_up = sma_high, sma_low
        else:
            ssl_down, ssl_up = sma_low, sma_high
        self._up_hist.appendleft(ssl_up)
        self._down_hist.appendleft(ssl_down)

    @property
    def initialized(self) -> bool:
        return len(self._up_hist) >= 2

    def buy_now(self) -> bool:
        if not self.initialized:
            return False
        return _crossed_over(
            self._up_hist[1],
            self._down_hist[1],
            self._up_hist[0],
            self._down_hist[0],
        )

    def sell_now(self) -> bool:
        if not self.initialized:
            return False
        return _crossed_over(
            self._down_hist[1],
            self._up_hist[1],
            self._down_hist[0],
            self._up_hist[0],
        )

    def buy_lookback(self, back: int) -> bool:
        for offset in range(back + 1):
            if offset + 1 >= len(self._up_hist):
                break
            if (
                self._up_hist[offset] > self._down_hist[offset]
                and self._up_hist[offset + 1] < self._down_hist[offset + 1]
            ):
                return True
        return False

    def sell_lookback(self, back: int) -> bool:
        for offset in range(back + 1):
            if offset + 1 >= len(self._up_hist):
                break
            if (
                self._up_hist[offset] < self._down_hist[offset]
                and self._up_hist[offset + 1] > self._down_hist[offset + 1]
            ):
                return True
        return False


class _Coral:
    def __init__(self, smoothing: float, constant_d: float) -> None:
        self._cd = constant_d
        self._c1 = 2.0 / (smoothing / 2.0 + 1.0 + 1.0)
        self._c2 = 1.0 - self._c1
        cd = constant_d
        self._c3 = 3.0 * (cd * cd + cd * cd * cd)
        self._c4 = -3.0 * (2.0 * cd * cd + cd + cd * cd * cd)
        self._c5 = 3.0 * cd + 1.0 + cd * cd * cd + 3.0 * cd * cd
        self._i1 = self._i2 = self._i3 = self._i4 = self._i5 = self._i6 = 0.0
        self._bfr: float | None = None
        self._color_hist: deque[int] = deque(maxlen=32)

    def update(self, src: float) -> None:
        self._i1 = self._c1 * src + self._c2 * self._i1
        self._i2 = self._c1 * self._i1 + self._c2 * self._i2
        self._i3 = self._c1 * self._i2 + self._c2 * self._i3
        self._i4 = self._c1 * self._i3 + self._c2 * self._i4
        self._i5 = self._c1 * self._i4 + self._c2 * self._i5
        self._i6 = self._c1 * self._i5 + self._c2 * self._i6
        prev = self._bfr
        cd = self._cd
        self._bfr = (
            -cd * cd * cd * self._i6
            + self._c3 * self._i5
            + self._c4 * self._i4
            + self._c5 * self._i3
        )
        if prev is None:
            color = 0
        elif self._bfr > prev:
            color = 1
        elif self._bfr < prev:
            color = -1
        else:
            color = 0
        self._color_hist.appendleft(color)

    def buy_now(self) -> bool:
        if len(self._color_hist) < 2:
            return False
        return self._color_hist[0] == 1 and self._color_hist[1] == -1

    def sell_now(self) -> bool:
        if len(self._color_hist) < 2:
            return False
        return self._color_hist[0] == -1 and self._color_hist[1] == 1

    def buy_lookback(self, back: int) -> bool:
        for offset in range(1, back + 1):
            if offset >= len(self._color_hist):
                break
            if self._color_hist[offset - 1] == 1 and self._color_hist[offset] == -1:
                return True
        return False

    def sell_lookback(self, back: int) -> bool:
        for offset in range(1, back + 1):
            if offset >= len(self._color_hist):
                break
            if self._color_hist[offset - 1] == -1 and self._color_hist[offset] == 1:
                return True
        return False


STRATEGY_SLUG = "gt51-harsi-ssl-coral-reversal-flip"


class Gt51HarsiSslCoralReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_harsi: bool = True
    harsi_lookback: PositiveInt = 6
    harsi_length: PositiveInt = 14
    harsi_smoothing: PositiveInt = 7
    use_ssl: bool = True
    ssl_lookback: PositiveInt = 1
    ssl_period: PositiveInt = 10
    use_coral: bool = True
    coral_lookback: PositiveInt = 4
    coral_smoothing: PositiveFloat = 9.0
    coral_constant_d: PositiveFloat = 0.4
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class Gt51HarsiSslCoralReversalFlip(Strategy):
    """GT 5.1 multi-indicator reversal flip with Pine defaults.

    FMZ index 3953 (Multi-Indicator-Trend-Reversal-Trading-Strategy.md). Default
    combo enables HARSI, SSL Channel and Coral Trend with lookbacks 6/1/4; all
    enabled legs must agree before ``strategy.entry`` long or short. Pine state
    machine alternates long-only then short-only entries. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    2026-08-18: HARSI HA close uses prior bar ``closeRSI`` (``openRSI``), not
    prior HA close, matching Pine ``f_rsiHeikinAshi``.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite combo closes the open position reduce-only first
    and defers the new entry until ``on_position_closed`` proves the account flat with no
    pending orders. The added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual average entry
    price (``avg_px_open``, so it survives restarts), then latches (cancel open orders, keep
    closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: Gt51HarsiSslCoralReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._harsi = _Harsi(int(config.harsi_length), int(config.harsi_smoothing))
        self._ssl = _Ssl(int(config.ssl_period))
        self._coral = _Coral(float(config.coral_smoothing), float(config.coral_constant_d))
        self._ready_long = True
        self._ready_short = False
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
        if not self._advance(bar, trade=True):
            return
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if self._ready_long and not self._ready_short and self._long_combo():
            if is_short:
                self._flip(OrderSide.BUY, close)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
            else:
                return
            self._ready_long = False
            self._ready_short = True
        elif self._ready_short and not self._ready_long and self._short_combo():
            if is_long:
                self._flip(OrderSide.SELL, close)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
            else:
                return
            self._ready_short = False
            self._ready_long = True

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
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

    def _long_combo(self) -> bool:
        checks: list[bool] = []
        if self.config.use_harsi:
            back = int(self.config.harsi_lookback)
            checks.append(
                self._harsi.buy_now()
                if back == 1
                else self._harsi.buy_lookback(back)
            )
        if self.config.use_ssl:
            back = int(self.config.ssl_lookback)
            checks.append(
                self._ssl.buy_now()
                if back == 0
                else self._ssl.buy_lookback(back)
            )
        if self.config.use_coral:
            back = int(self.config.coral_lookback)
            checks.append(
                self._coral.buy_now()
                if back == 1
                else self._coral.buy_lookback(back)
            )
        return bool(checks) and all(checks)

    def _short_combo(self) -> bool:
        checks: list[bool] = []
        if self.config.use_harsi:
            back = int(self.config.harsi_lookback)
            checks.append(
                self._harsi.sell_now()
                if back == 1
                else self._harsi.sell_lookback(back)
            )
        if self.config.use_ssl:
            back = int(self.config.ssl_lookback)
            checks.append(
                self._ssl.sell_now()
                if back == 0
                else self._ssl.sell_lookback(back)
            )
        if self.config.use_coral:
            back = int(self.config.coral_lookback)
            checks.append(
                self._coral.sell_now()
                if back == 1
                else self._coral.sell_lookback(back)
            )
        return bool(checks) and all(checks)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._harsi.update(high, low, close)
        self._ssl.update(high, low, close)
        self._coral.update(close)
        return self._harsi.initialized and len(self._ssl._up_hist) >= 2

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ready_long = True
        self._ready_short = False
        self._exit_pending = False
        self._deferred_entry = None
