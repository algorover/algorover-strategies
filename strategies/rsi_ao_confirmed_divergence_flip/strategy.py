from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import BollingerBands, MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ao-confirmed-divergence-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class RsiAoConfirmedDivergenceFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 30
    bb_mult: PositiveFloat = 2.0
    rsi_period: PositiveInt = 14
    overbought_level: PositiveFloat = 70.0
    oversold_level: PositiveFloat = 30.0
    ao_fast: PositiveInt = 5
    ao_slow: PositiveInt = 34
    short_lookback: PositiveInt = 5
    long_lookback: PositiveInt = 25
    warmup_days: PositiveInt = 60
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiAoConfirmedDivergenceFlip(Strategy):
    """RSI and Awesome Oscillator dual divergence with Bollinger exits.

    FMZ index 4979 (确认发散策略Confirmed-Divergence-Strategy.md). Bullish divergence
    requires price/RSI/AO higher-low patterns with oversold RSI gate; bearish mirrors
    with overbought gate. Entries on divergence; long exits on ``crossunder(close, upper)``
    and short exits on ``crossover(close, lower)``. Pine stop entries at BB bands are
    ported as market entries on the signal bar. Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). A signal against an open position closes it reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending
    (the port closed and opened in the same bar). An entry on the same bar as a Bollinger
    exit also waits for that close to fill. The Bollinger band exits are kept but are not
    loss exits. The source has no loss exit, so ``stop_loss_pct`` closes when a completed
    signal bar breaches that distance from the actual average entry (also after a restart);
    a net position without a strategy position record is closed. Risk exits latch (cancel
    orders, reduce-only close) until flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: RsiAoConfirmedDivergenceFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.short_lookback >= config.long_lookback:
            raise ValueError("short_lookback must be less than long_lookback")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bb = BollingerBands(
            int(config.bb_length),
            float(config.bb_mult),
            ma_type=MovingAverageType.SIMPLE,
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._ao_fast = SimpleMovingAverage(int(config.ao_fast))
        self._ao_slow = SimpleMovingAverage(int(config.ao_slow))
        self._hl2_values: deque[float] = deque(maxlen=int(config.ao_slow))
        self._closes: deque[float] = deque(maxlen=int(config.long_lookback) + int(config.short_lookback) + 2)
        self._rsis: deque[float] = deque(maxlen=int(config.long_lookback) + int(config.short_lookback) + 2)
        self._aos: deque[float] = deque(maxlen=int(config.long_lookback) + int(config.short_lookback) + 2)
        self._low_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._high_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._rsi_low_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._rsi_high_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._ao_low_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._ao_high_z_hist: deque[float] = deque(maxlen=int(config.short_lookback) + 2)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
        signals = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return

        close = bar.close.as_double()
        closing = False
        if signals["long_exit"] and is_long:
            self.close_all_positions(trade_id, reduce_only=True)
            is_long, closing = False, True
        if signals["short_exit"] and is_short:
            self.close_all_positions(trade_id, reduce_only=True)
            is_short, closing = False, True

        if closing:
            # A close was just submitted: the entry waits until it fills with nothing pending.
            if signals["long_entry"] and not is_long:
                self._deferred_entry = (OrderSide.BUY, close)
            elif signals["short_entry"] and not is_short:
                self._deferred_entry = (OrderSide.SELL, close)
            return

        if self._has_pending():
            return

        if signals["long_entry"] and not is_long:
            if is_short:
                self._flip(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif signals["short_entry"] and not is_short:
            if is_long:
                self._flip(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _rolling_low(self, values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        window = list(values)[-length:]
        return min(window)

    def _rolling_high(self, values: deque[float], length: int) -> float | None:
        if len(values) < length:
            return None
        window = list(values)[-length:]
        return max(window)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        hl2 = (bar.high.as_double() + bar.low.as_double()) / 2.0
        self._bb.update_raw(close, close, close)
        self._rsi.update_raw(close)
        self._hl2_values.append(hl2)
        if len(self._hl2_values) >= int(self.config.ao_fast):
            self._ao_fast.update_raw(hl2)
        if len(self._hl2_values) >= int(self.config.ao_slow):
            self._ao_slow.update_raw(hl2)
        if not self._bb.initialized or not self._rsi.initialized:
            return None
        if not self._ao_fast.initialized or not self._ao_slow.initialized:
            return None

        rsi = float(self._rsi.value) * 100.0
        ao = float(self._ao_fast.value) - float(self._ao_slow.value)
        upper = float(self._bb.upper)
        lower = float(self._bb.lower)

        self._closes.append(close)
        self._rsis.append(rsi)
        self._aos.append(ao)

        x = int(self.config.short_lookback)
        z = int(self.config.long_lookback)
        low_x = self._rolling_low(self._closes, x)
        low_z = self._rolling_low(self._closes, z)
        high_x = self._rolling_high(self._closes, x)
        high_z = self._rolling_high(self._closes, z)
        rsi_low_x = self._rolling_low(self._rsis, x)
        rsi_low_z = self._rolling_low(self._rsis, z)
        rsi_high_x = self._rolling_high(self._rsis, x)
        rsi_high_z = self._rolling_high(self._rsis, z)
        ao_low_x = self._rolling_low(self._aos, x)
        ao_low_z = self._rolling_low(self._aos, z)
        ao_high_x = self._rolling_high(self._aos, x)
        ao_high_z = self._rolling_high(self._aos, z)

        bullish = bearish = False
        if (
            low_x is not None
            and low_z is not None
            and len(self._low_z_hist) >= x
            and rsi_low_x is not None
            and rsi_low_z is not None
            and len(self._rsi_low_z_hist) >= x
            and ao_low_x is not None
            and ao_low_z is not None
            and len(self._ao_low_z_hist) >= x
        ):
            prev_low_z = self._low_z_hist[-x]
            prev_rsi_low_z = self._rsi_low_z_hist[-x]
            prev_ao_low_z = self._ao_low_z_hist[-x]
            src_ll = close > low_x and low_x < prev_low_z
            rsi_hl = rsi > rsi_low_x and rsi_low_x > prev_rsi_low_z and rsi_low_z < float(
                self.config.oversold_level,
            )
            ao_hl = ao > ao_low_x and ao_low_x > prev_ao_low_z and ao_low_x < 0.0
            bullish = src_ll and rsi_hl and ao_hl

        if (
            high_x is not None
            and high_z is not None
            and len(self._high_z_hist) >= x
            and rsi_high_x is not None
            and rsi_high_z is not None
            and len(self._rsi_high_z_hist) >= x
            and ao_high_x is not None
            and ao_high_z is not None
            and len(self._ao_high_z_hist) >= x
        ):
            prev_high_z = self._high_z_hist[-x]
            prev_rsi_high_z = self._rsi_high_z_hist[-x]
            prev_ao_high_z = self._ao_high_z_hist[-x]
            src_hh = close < high_x and high_x > prev_high_z
            rsi_lh = rsi < rsi_high_x and rsi_high_x < prev_rsi_high_z and rsi_high_z > float(
                self.config.overbought_level,
            )
            ao_lh = ao < ao_high_x and ao_high_x < prev_ao_high_z and ao_high_x > 0.0
            bearish = src_hh and rsi_lh and ao_lh

        if low_z is not None:
            self._low_z_hist.append(low_z)
        if high_z is not None:
            self._high_z_hist.append(high_z)
        if rsi_low_z is not None:
            self._rsi_low_z_hist.append(rsi_low_z)
        if rsi_high_z is not None:
            self._rsi_high_z_hist.append(rsi_high_z)
        if ao_low_z is not None:
            self._ao_low_z_hist.append(ao_low_z)
        if ao_high_z is not None:
            self._ao_high_z_hist.append(ao_high_z)

        if not trade:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
            return None

        long_exit = short_exit = False
        if self._prev_close is not None and self._prev_lower is not None and self._prev_upper is not None:
            long_exit = _crossed_under(self._prev_close, self._prev_upper, close, upper)
            short_exit = _crossed_over(self._prev_close, self._prev_lower, close, lower)

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        return {
            "long_entry": bullish,
            "short_entry": bearish,
            "long_exit": long_exit,
            "short_exit": short_exit,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bb.reset()
        self._rsi.reset()
        self._ao_fast.reset()
        self._ao_slow.reset()
        self._hl2_values.clear()
        self._closes.clear()
        self._rsis.clear()
        self._aos.clear()
        self._low_z_hist.clear()
        self._high_z_hist.clear()
        self._rsi_low_z_hist.clear()
        self._rsi_high_z_hist.clear()
        self._ao_low_z_hist.clear()
        self._ao_high_z_hist.clear()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
