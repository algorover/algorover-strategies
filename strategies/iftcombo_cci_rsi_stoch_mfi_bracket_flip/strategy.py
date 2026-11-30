from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _ift(value: float) -> float:
    e = exp(2.0 * value)
    return (e - 1.0) / (e + 1.0)


class _Wma:
    def __init__(self, length: int) -> None:
        self._length = length
        self._values: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, src: float) -> float | None:
        self._values.append(src)
        if len(self._values) < self._length:
            return None
        weights = sum(range(1, self._length + 1))
        self.value = sum(v * (i + 1) for i, v in enumerate(self._values)) / weights
        return self.value


class _Cci:
    def __init__(self, length: int) -> None:
        self._length = length
        self._tp: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        tp = (high + low + close) / 3.0
        self._tp.append(tp)
        if len(self._tp) < self._length:
            return None
        window = list(self._tp)
        mean = sum(window) / self._length
        dev = sum(abs(x - mean) for x in window) / self._length
        if dev <= 1e-12:
            self.value = 0.0
        else:
            self.value = (tp - mean) / (0.015 * dev)
        return self.value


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
            rs = self._up / self._down
            self.value = 100.0 - 100.0 / (1.0 + rs)


class _Stoch:
    def __init__(self, length: int) -> None:
        self._length = length
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._closes) < self._length:
            return None
        hi = max(self._highs)
        lo = min(self._lows)
        if hi <= lo:
            self.value = 50.0
        else:
            self.value = 100.0 * (close - lo) / (hi - lo)
        return self.value


class _Mfi:
    def __init__(self, length: int) -> None:
        self._length = length
        self._prev_hlc3: float | None = None
        self._pos_flow: deque[float] = deque(maxlen=length)
        self._neg_flow: deque[float] = deque(maxlen=length)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        hlc3 = (high + low + close) / 3.0
        change = 0.0 if self._prev_hlc3 is None else hlc3 - self._prev_hlc3
        self._prev_hlc3 = hlc3
        pos = volume * hlc3 if change > 0.0 else 0.0
        neg = volume * hlc3 if change < 0.0 else 0.0
        self._pos_flow.append(pos)
        self._neg_flow.append(neg)
        if len(self._pos_flow) < self._length:
            return None
        up = sum(self._pos_flow)
        lo = sum(self._neg_flow)
        if lo <= 1e-12:
            self.value = 100.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + up / lo)
        return self.value


STRATEGY_SLUG = "iftcombo-cci-rsi-stoch-mfi-bracket-flip"


def bracket_levels(side: int, entry: float, stop_loss_pct: float, take_profit_pct: float) -> tuple[float, float]:
    """Return (stop, take_profit) prices; percent inputs are fractions of the entry price."""
    if side == 1:
        return entry * (1.0 - stop_loss_pct), entry * (1.0 + take_profit_pct)
    return entry * (1.0 + stop_loss_pct), entry * (1.0 - take_profit_pct)


class IftcomboCciRsiStochMfiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 5
    wma_length: PositiveInt = 9
    rsi_length: PositiveInt = 5
    stoch_length: PositiveInt = 5
    mfi_length: PositiveInt = 5
    signal_long_threshold: float = -0.5
    signal_short_threshold: float = 0.5
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IftcomboCciRsiStochMfiBracketFlip(Strategy):
    """IFTCOMBO average with percent brackets and signal closes.

    FMZ index 3949 (Multi-Indicator-Dynamic-Trading-Optimization-Strategy.md).
    Pine averages IFT-smoothed CCI/RSI/Stoch/MFI; long on ``crossover(AVINV,-0.5)``,
    short on ``crossunder(AVINV,0.5)``; ``strategy.close`` on opposite threshold
    cross; ``0.5%`` stop and ``1%`` take-profit from entry. Source ``period: 4h``
    → ``4-HOUR-LAST-EXTERNAL``.

    Managed runtime (Strategy Refactor V3): openings are sized by
    ``capital_fraction_decision`` with the Runtime exposure snapshot. Reversals
    close reduce-only first and open the new side only once flat with nothing
    pending. A bracket hit latches a reduce-only exit (cancel orders, keep
    closing) until flat; a position without recorded bracket state (restart)
    rebuilds the bracket from the actual average fill.
    """

    def __init__(self, config: IftcomboCciRsiStochMfiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be in [0.0001, 1)")
        if not config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._cci = _Cci(int(config.cci_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._stoch = _Stoch(int(config.stoch_length))
        self._mfi = _Mfi(int(config.mfi_length))
        self._wma_cci = _Wma(int(config.wma_length))
        self._wma_rsi = _Wma(int(config.wma_length))
        self._wma_stoch = _Wma(int(config.wma_length))
        self._wma_mfi = _Wma(int(config.wma_length))
        self._avinv: float | None = None
        self._prev_avinv: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None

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
        prev_avinv = self._prev_avinv
        avinv = self._advance(bar, trade=True)
        self._process(bar, prev_avinv, avinv)

    def _process(self, bar: Bar, prev_avinv: float | None, avinv: float | None) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        # Bracket risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or (side != 0 and self._bracket_hit(side, high, low)):
            self._latch_exit(side)
            return
        if avinv is None or prev_avinv is None:
            return

        long_thr = float(self.config.signal_long_threshold)
        short_thr = float(self.config.signal_short_threshold)
        target = 0
        if _crossed_over(prev_avinv, long_thr, avinv, long_thr):
            target = 1
        elif _crossed_under(prev_avinv, short_thr, avinv, short_thr):
            target = -1
        if target == 0 or target == side:
            return
        if side != 0:
            # Source signal close on the opposite threshold, then reversal once flat.
            self._pending_reversal = target
            self._reset_bracket()
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._pending_reversal = 0
        self._enter(target, close)

    def _advance(self, bar: Bar, *, trade: bool) -> float | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._cci.update(high, low, close)
        self._rsi.update(close)
        self._stoch.update(high, low, close)
        self._mfi.update(high, low, close, volume)
        if not (
            self._cci.value is not None
            and self._rsi.initialized
            and self._stoch.value is not None
            and self._mfi.value is not None
        ):
            return None
        v11 = 0.1 * (self._cci.value / 4.0)
        v12 = 0.1 * (self._rsi.value - 50.0)
        v1 = 0.1 * (self._stoch.value - 50.0)
        v13 = 0.1 * (self._mfi.value - 50.0)
        if (
            self._wma_cci.update(v11) is None
            or self._wma_rsi.update(v12) is None
            or self._wma_stoch.update(v1) is None
            or self._wma_mfi.update(v13) is None
        ):
            return None
        inv1 = _ift(float(self._wma_cci.value))
        inv2 = _ift(float(self._wma_rsi.value))
        inv_line = _ift(float(self._wma_stoch.value))
        inv3 = _ift(float(self._wma_mfi.value))
        self._prev_avinv = self._avinv
        self._avinv = (inv1 + inv2 + inv_line + inv3) / 4.0
        return self._avinv

    def _bracket_hit(self, side: int, high: float, low: float) -> bool:
        """Check the entry bracket; rebuild it from the actual average fill when missing."""
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            average = self._average_entry()
            if average is None:
                return True
            self._stop_price, self._take_profit_price = bracket_levels(
                side, average, float(self.config.stop_loss_pct), float(self.config.take_profit_pct),
            )
        if side == 1:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self._reset_bracket()
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._enter(target, self._last_close)

    def _reset_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, target: int, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self._stop_price, self._take_profit_price = bracket_levels(
            target, price, float(self.config.stop_loss_pct), float(self.config.take_profit_pct),
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=qty,
                reduce_only=False,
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
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._avinv = self._prev_avinv = None
        self._reset_bracket()
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
