from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "multi-signal-momentum-aggregate"
MIN_STOP_LOSS_PCT = 0.1


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0
        self._prev_line: float | None = None
        self._prev_signal: float | None = None

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def snapshot_prev(self) -> tuple[float | None, float | None]:
        return self._prev_line, self._prev_signal

    def update_raw(self, close: float) -> tuple[float, float]:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if self.fast.initialized and self.slow.initialized:
            self.line = self.fast.value - self.slow.value
            self.signal.update_raw(self.line)
        macd = float(self.line)
        sig = float(self.signal.value) if self.signal.initialized else macd
        return macd, sig

    def commit_prev(self) -> None:
        if self.initialized:
            self._prev_line = float(self.line)
            self._prev_signal = float(self.signal.value)


class MultiSignalMomentumAggregateConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_short: PositiveInt = 50
    ema_long: PositiveInt = 100
    ma_period: PositiveInt = 50
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    rsi_period: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    bb_period: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    min_backtest_year: PositiveInt = 2019
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.26


class MultiSignalMomentumAggregate(Strategy):
    """OR-aggregated MA/MACD/RSI/BB/EMA stance entries with close-then-open flips.

    FMZ index 3089 (Momentum-Indicator-Aggregation-Trading-Strategy.md). Executable
    Pine OR-combines ``maCrossUp``, ``macdCrossUp``, ``rsiOversoldSignal``,
    ``bbBreakUp``, and ``emaCrossUp`` (with ``yearin >= year``) for longs; mirror
    for shorts via ``else if``. Fibonacci ``alSignal``/``satSignal`` and unused
    ``exitSignal`` omitted. ``emaCrossUp`` is state ``ema1 >= ema2``, not a cross.
    ``maCrossUp`` is ``ta.crossover(ma, close)`` (MA over price), not price over MA.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Managed capital-fraction
    sizing replaces fixed qty. Review 2026-08-13: fix MA cross operand order vs Pine.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. An opposite signal closes the open
    position reduce-only first and opens the new side only after
    ``on_position_closed`` proves the account flat with no pending orders. The
    source defines no loss exit; a percent stop from the actual average entry
    (``stop_loss_pct``) is checked on completed signal bars and latches: cancel open
    orders and keep closing reduce-only until actually flat. Nautilus RSI is 0-1
    while the RSI thresholds use the Pine 0-100 scale; the comparison is kept
    unchanged per owner decision (declared in the manifest).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, percent stop and exit latch.
    """

    def __init__(self, config: MultiSignalMomentumAggregateConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not MIN_STOP_LOSS_PCT <= float(config.stop_loss_pct) < 100.0:
            raise ValueError(f"stop_loss_pct must be in [{MIN_STOP_LOSS_PCT}, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._ema_short = ExponentialMovingAverage(int(config.ema_short))
        self._ema_long = ExponentialMovingAverage(int(config.ema_long))
        self._ma = SimpleMovingAverage(int(config.ma_period))
        self._macd = _Macd(int(config.macd_fast), int(config.macd_slow), int(config.macd_signal))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=int(config.bb_period) + 5)
        self._prev_close: float | None = None
        self._prev_ma: float | None = None
        self._prev_middle: float | None = None
        self._prev_rsi: float | None = None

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
        buy_sig, sell_sig = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        close = bar.close.as_double()
        # Opposite signal closes first; the new side opens only when flat.
        if buy_sig:
            if not is_long:
                self._stage(OrderSide.BUY, close, opposite_open=is_short)
        elif sell_sig:
            if not is_short:
                self._stage(OrderSide.SELL, close, opposite_open=is_long)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_ma = self._prev_ma
        prev_middle = self._prev_middle
        prev_rsi = self._prev_rsi
        prev_macd_line, prev_macd_signal = self._macd.snapshot_prev()

        self._ema_short.update_raw(close)
        self._ema_long.update_raw(close)
        self._ma.update_raw(close)
        self._rsi.update_raw(close)
        self._closes.append(close)
        macd_line, macd_signal = self._macd.update_raw(close)

        stdev = pine_stdev(self._closes, int(self.config.bb_period))
        buy_sig = sell_sig = False
        if (
            trade
            and prev_close is not None
            and prev_ma is not None
            and prev_middle is not None
            and prev_rsi is not None
            and prev_macd_line is not None
            and prev_macd_signal is not None
            and self._ema_short.initialized
            and self._ema_long.initialized
            and self._ma.initialized
            and self._rsi.initialized
            and self._macd.initialized
            and stdev is not None
        ):
            ma_val = float(self._ma.value)
            rsi_val = float(self._rsi.value)
            ema_short = float(self._ema_short.value)
            ema_long = float(self._ema_long.value)
            basis = float(self._ma.value)
            dev = float(self.config.bb_std) * stdev
            upper = basis + dev
            lower = basis - dev
            middle = basis

            ma_cross_up = crossed_over(prev_ma, prev_close, ma_val, close)
            ma_cross_down = crossed_under(prev_ma, prev_close, ma_val, close)
            macd_cross_up = crossed_over(prev_macd_line, prev_macd_signal, macd_line, macd_signal)
            macd_cross_down = crossed_under(prev_macd_line, prev_macd_signal, macd_line, macd_signal)
            rsi_oversold = rsi_val < float(self.config.rsi_oversold) and crossed_under(
                prev_rsi, 50.0, rsi_val, 50.0
            )
            rsi_overbought = rsi_val > float(self.config.rsi_overbought) and crossed_over(
                prev_rsi, 50.0, rsi_val, 50.0
            )
            bb_break_up = close > upper and crossed_over(prev_close, prev_middle, close, middle)
            bb_break_down = close < lower and crossed_under(prev_close, prev_middle, close, middle)
            ema_cross_up = ema_short >= ema_long
            ema_cross_down = ema_long < ema_short
            bar_year = bar.ts_event // 1_000_000_000
            year_ok = datetime.fromtimestamp(bar_year, tz=timezone.utc).year >= int(
                self.config.min_backtest_year
            )

            buy_sig = (
                ma_cross_up
                or macd_cross_up
                or rsi_oversold
                or bb_break_up
                or (ema_cross_up and year_ok)
            )
            sell_sig = (
                ma_cross_down
                or macd_cross_down
                or rsi_overbought
                or bb_break_down
                or (ema_cross_down and year_ok)
            )

        self._macd.commit_prev()
        self._prev_close = close
        if self._ma.initialized:
            self._prev_ma = float(self._ma.value)
        if stdev is not None and self._ma.initialized:
            basis = float(self._ma.value)
            self._prev_middle = basis
        if self._rsi.initialized:
            self._prev_rsi = float(self._rsi.value)
        return buy_sig, sell_sig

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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stage(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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

    def _stop_hit(self, high: float, low: float, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 for exact boundaries."""
        avg = self._avg_entry()
        if avg <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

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
        self._exit_pending = False
        self._deferred_entry = None
        self._closes.clear()
        self._prev_close = None
        self._prev_ma = None
        self._prev_middle = None
        self._prev_rsi = None
        self._macd = _Macd(
            int(self.config.macd_fast),
            int(self.config.macd_slow),
            int(self.config.macd_signal),
        )
