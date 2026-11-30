from __future__ import annotations

import math
from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, BollingerBands, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma821-angle-contrarian-bracket"


class Sma821AngleContrarianBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 8
    slow_sma_length: PositiveInt = 21
    angle_threshold: PositiveInt = 7
    angle_lookback: PositiveInt = 2
    atr_length: PositiveInt = 10
    cross_lookback: PositiveInt = 15
    take_profit_pct: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 1.0
    reverse_candle_pct: PositiveFloat = 1.4
    bb_length: PositiveInt = 20
    bb_std: PositiveFloat = 2.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Sma821AngleContrarianBracket(Strategy):
    """SMA8/21 contrarian entries with angle filter and percent brackets.

    FMZ index 5052 (Dual-Moving-Average-Crossover-Persistent-Uptrend-Strategy.md).
    Executable Pine arms ``long``/``short`` from recent crossover plus slow-SMA
    angle, then **inverts** entries (``short`` signal opens long, ``long`` opens
    short).     Percent TP/SL, BB(20,2) band exits, and strong-candle reversals after
    take-profit match Pine. Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.

    2026-08-20 review: always advance indicators/cross history before exits
    (Pine updates ``crosso``/``crossu`` every bar, even while positioned).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing replaces
    ``notional_fraction`` of the account balance; signal flips close reduce-only first
    and open only once flat; the entry-fixed TP/SL brackets are kept, rebuilt from the
    average fill after a restart, and the stop latches reduce-only closes.
    """

    def __init__(self, config: Sma821AngleContrarianBracketConfig) -> None:
        super().__init__(config)
        if config.fast_sma_length >= config.slow_sma_length:
            raise ValueError("fast_sma_length must be less than slow_sma_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close: float | None = None
        self._fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._bb = BollingerBands(int(config.bb_length), float(config.bb_std))
        self._slow_history: deque[float] = deque(maxlen=int(config.angle_lookback) + 1)
        self._cross_up_flags: deque[bool] = deque(maxlen=int(config.cross_lookback))
        self._cross_down_flags: deque[bool] = deque(maxlen=int(config.cross_lookback))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0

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
        close = bar.close.as_double()
        self._last_close = close
        side = self._current_side()
        if self._exit_pending or self._has_pending():
            self._advance(bar, trade=False)
            if self._exit_pending:
                self._latch_exit(side)
            return

        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_sig, short_sig = self._advance(bar, trade=True)

        bb_upper = bb_lower = None
        if self._bb.initialized:
            bb_upper = float(self._bb.upper)
            bb_lower = float(self._bb.lower)

        if side != 0 and not self._ensure_brackets(side):
            # Restarted position without an average fill: no bracket reference.
            self._latch_exit(side)
            return
        reverse_move = close * float(self.config.reverse_candle_pct) / 100.0
        if side == 1:
            if high > self._long_tp:
                if (close - open_px) > reverse_move:
                    self._reverse_to(-1, side, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif close < self._long_sl:
                self._latch_exit(side)
            elif bb_upper is not None and open_px >= bb_upper and close >= bb_upper:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif side == -1:
            if low < self._short_tp:
                if (open_px - close) > reverse_move:
                    self._reverse_to(1, side, close)
                else:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
            elif close > self._short_sl:
                self._latch_exit(side)
            elif bb_lower is not None and open_px < bb_lower and close < bb_lower:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif short_sig:
            # Contrarian: the short setup opens long.
            self._reverse_to(1, side, close)
        elif long_sig:
            self._reverse_to(-1, side, close)

    def _ensure_brackets(self, side: int) -> bool:
        """Entry-fixed brackets; rebuilt from the average fill for a restarted position."""
        if side == 1 and (self._long_tp <= 0.0 or self._long_sl <= 0.0):
            reference = self._average_entry()
            if reference is None:
                return False
            self._set_long_brackets(reference)
        elif side == -1 and (self._short_tp <= 0.0 or self._short_sl <= 0.0):
            reference = self._average_entry()
            if reference is None:
                return False
            self._set_short_brackets(reference)
        return True

    def _clear_brackets(self) -> None:
        self._long_tp = self._long_sl = self._short_tp = self._short_sl = 0.0

    def _set_long_brackets(self, close: float) -> None:
        tp_frac = float(self.config.take_profit_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        self._long_tp = close * (1.0 + tp_frac)
        self._long_sl = close * (1.0 - sl_frac)

    def _set_short_brackets(self, close: float) -> None:
        tp_frac = float(self.config.take_profit_pct) / 100.0
        sl_frac = float(self.config.stop_loss_pct) / 100.0
        self._short_tp = close * (1.0 - tp_frac)
        self._short_sl = close * (1.0 + sl_frac)

    def _angle(self) -> float | None:
        lookback = int(self.config.angle_lookback)
        if not self._atr.initialized or len(self._slow_history) <= lookback:
            return None
        slow_now = self._slow_history[-1]
        slow_prev = self._slow_history[-(lookback + 1)]
        atr_val = float(self._atr.value)
        if atr_val <= 0.0:
            return None
        rad2degree = 180.0 / math.pi
        return rad2degree * math.atan((slow_now - slow_prev) / atr_val / lookback)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.handle_bar(bar)
        self._bb.handle_bar(bar)

        cross_up = cross_down = False
        if self._fast.initialized and self._slow.initialized and prev_fast is not None and prev_slow is not None:
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            cross_up = prev_fast <= prev_slow and fast_val > slow_val
            cross_down = prev_fast >= prev_slow and fast_val < slow_val
            self._prev_fast = fast_val
            self._prev_slow = slow_val

        self._cross_up_flags.append(cross_up)
        self._cross_down_flags.append(cross_down)
        if self._slow.initialized:
            self._slow_history.append(float(self._slow.value))

        long_sig = short_sig = False
        if trade:
            angle = self._angle()
            if angle is not None:
                crossed_up_recent = any(self._cross_up_flags)
                crossed_down_recent = any(self._cross_down_flags)
                long_sig = crossed_up_recent and angle > float(self.config.angle_threshold)
                short_sig = crossed_down_recent and angle < -float(self.config.angle_threshold)
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse_to(self, target: int, side: int, price: float) -> None:
        if side != 0:
            # Close-then-open: the replacement is sized only once the account is flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, price)

    def on_position_closed(self, event) -> None:
        self._clear_brackets()
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _submit_entry(self, target: int, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY if target == 1 else OrderSide.SELL,
                quantity=quantity,
                reduce_only=False,
            ),
        )
        if target == 1:
            self._set_long_brackets(price)
        else:
            self._set_short_brackets(price)

    def _quantity(self, price: float):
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
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._bb.reset()
        self._slow_history.clear()
        self._cross_up_flags.clear()
        self._cross_down_flags.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._long_tp = 0.0
        self._long_sl = 0.0
        self._short_tp = 0.0
        self._short_sl = 0.0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
