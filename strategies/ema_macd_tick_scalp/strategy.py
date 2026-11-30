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


class _Macd:
    def __init__(self, fast_period: int, slow_period: int, signal_period: int) -> None:
        self.fast = ExponentialMovingAverage(fast_period)
        self.slow = ExponentialMovingAverage(slow_period)
        self.signal = ExponentialMovingAverage(signal_period)
        self.line = 0.0

    @property
    def initialized(self) -> bool:
        return self.fast.initialized and self.slow.initialized and self.signal.initialized

    def update_raw(self, close: float) -> float:
        self.fast.update_raw(close)
        self.slow.update_raw(close)
        if not self.fast.initialized or not self.slow.initialized:
            return 0.0
        self.line = self.fast.value - self.slow.value
        self.signal.update_raw(self.line)
        if not self.signal.initialized:
            return 0.0
        return self.line - self.signal.value

    def reset(self) -> None:
        self.fast.reset()
        self.slow.reset()
        self.signal.reset()
        self.line = 0.0


STRATEGY_SLUG = "ema-macd-tick-scalp"


class EmaMacdTickScalpConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 50
    ema_slow_period: PositiveInt = 200
    macd_fast_period: PositiveInt = 12
    macd_slow_period: PositiveInt = 26
    macd_signal_period: PositiveInt = 9
    tick_avg_length: PositiveInt = 72
    tick_avg_multiplier: PositiveFloat = 2.0
    max_trades_after_cross: PositiveInt = 3
    min_ema_diff: PositiveFloat = 100.0
    take_profit_pct: PositiveFloat = 0.005
    stop_loss_pct: PositiveFloat = 0.004
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.2
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.24


class EmaMacdTickScalp(Strategy):
    """EMA trend filter with MACD histogram tick-color breakout scalping.

    FMZ index 3153 (Joanne-on-Crypto-Dual-Moving-Average-with-MACD-Scalping-Strategy.md).
    Pine 50/200 EMA trend with MACD histogram tick coloring: entries when color
    breaks from neutral gray while EMA spread exceeds ``min_ema_diff`` and trade
    counter allows. Limit entries approximated as market on signal bar; Pine
    absolute ``min_ema_diff`` kept as price units. MACD computed on chart bars
    (Pine used 15m security on 1h chart). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-13: neutral tick color and ``saadown/saaup`` latch use ``s3``
    (``saa`` on non-1m charts), not raw ``ss`` histogram.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The fractional stop/take-profit brackets are measured from the
    actual average entry price (``avg_px_open``) on completed bars, so they survive a
    restart; a hit cancels open orders and latches reduce-only closing until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    brackets anchored to the actual average entry, exit latch.
    """

    def __init__(self, config: EmaMacdTickScalpConfig) -> None:
        super().__init__(config)
        if config.ema_fast_period >= config.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct must be at least 0.0001 and below 1")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be above 0 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema50 = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema200 = ExponentialMovingAverage(int(config.ema_slow_period))
        self._macd = _Macd(
            int(config.macd_fast_period),
            int(config.macd_slow_period),
            int(config.macd_signal_period),
        )
        self._hist_window: deque[float] = deque(maxlen=5)
        self._cloud_down_ema = ExponentialMovingAverage(int(config.tick_avg_length))
        self._cloud_up_ema = ExponentialMovingAverage(int(config.tick_avg_length))
        self._saadown: float | None = None
        self._saaup: float | None = None
        self._prev_coro_neutral = True
        self._prev_bull = False
        self._trade_counter = 0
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
        signal = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        bracket_hit = in_position and self._bracket_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or bracket_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signal is None or self._has_pending():
            return
        side, entry_price = signal
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, entry_price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, entry_price)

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

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Fractional stop / take-profit from the actual average entry price (completed bar)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        # Fractions are compared in percent units scaled by 100 to avoid float boundary misses.
        sl = float(self.config.stop_loss_pct) * 100.0
        tp = float(self.config.take_profit_pct) * 100.0
        if is_long:
            return low * 100.0 <= entry * (100.0 - sl) or high * 100.0 >= entry * (100.0 + tp)
        return high * 100.0 >= entry * (100.0 + sl) or low * 100.0 <= entry * (100.0 - tp)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[OrderSide, float] | None:
        close = bar.close.as_double()
        self._ema50.update_raw(close)
        self._ema200.update_raw(close)
        hist = self._macd.update_raw(close)

        if not self._ema50.initialized or not self._ema200.initialized or not self._macd.initialized:
            return None

        ema50 = float(self._ema50.value)
        ema200 = float(self._ema200.value)
        bull = ema50 > ema200
        if bull != self._prev_bull:
            self._trade_counter = 0
        self._prev_bull = bull

        self._hist_window.append(hist)
        if len(self._hist_window) < 5:
            return None

        hist_vals = list(self._hist_window)
        ss = hist_vals[-1]
        s3 = max(hist_vals) if ss > 0.0 else min(hist_vals)
        saa = s3
        saa2 = saa * float(self.config.tick_avg_multiplier)

        if self._saadown is None:
            self._saadown = saa2
            self._saaup = saa2
        if saa >= 0.0:
            self._saadown = saa2
        else:
            self._saaup = saa2

        self._cloud_down_ema.update_raw(self._saadown)
        self._cloud_up_ema.update_raw(self._saaup)
        if not self._cloud_down_ema.initialized or not self._cloud_up_ema.initialized:
            return None

        verr = float(self._cloud_down_ema.value)
        dowww = float(self._cloud_up_ema.value)
        minl = verr
        maxl = dowww

        color_momentum = not (s3 <= minl and s3 >= maxl)
        coro_neutral = (s3 > 0.0 and bull) or (s3 <= 0.0 and not bull) or not color_momentum

        entry_side: OrderSide | None = None
        if trade and not coro_neutral:
            spread = abs(ema50 - ema200)
            if (
                self._trade_counter < int(self.config.max_trades_after_cross)
                and spread > float(self.config.min_ema_diff)
            ):
                if not bull:
                    entry_side = OrderSide.SELL
                elif bull:
                    entry_side = OrderSide.BUY
                if entry_side is not None:
                    self._trade_counter += 1

        self._prev_coro_neutral = coro_neutral
        if entry_side is None:
            return None
        return entry_side, close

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema50.reset()
        self._ema200.reset()
        self._macd.reset()
        self._hist_window.clear()
        self._cloud_down_ema.reset()
        self._cloud_up_ema.reset()
        self._saadown = None
        self._saaup = None
        self._prev_coro_neutral = True
        self._prev_bull = False
        self._trade_counter = 0
        self._exit_pending = False
        self._deferred_entry = None
