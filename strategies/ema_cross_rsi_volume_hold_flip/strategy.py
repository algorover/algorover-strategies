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
from nautilus_trader.indicators import ExponentialMovingAverage, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-cross-rsi-volume-hold-flip"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaCrossRsiVolumeHoldFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_length: PositiveInt = 34
    ema_slow_length: PositiveInt = 89
    rsi_length: PositiveInt = 14
    rsi_long_floor: PositiveFloat = 30.0
    rsi_short_ceiling: PositiveFloat = 70.0
    volume_ma_length: PositiveInt = 20
    volume_spike_mult: PositiveFloat = 3.0
    max_hold_bars: PositiveInt = 15
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaCrossRsiVolumeHoldFlip(Strategy):
    """EMA cross with RSI filter, volume bracket refresh, bar hold and EMA stop.

    FMZ index 3963 (Multi-Indicator-Dynamic-Trading-Strategy.md).
    Long on EMA34/89 bullish cross with RSI above 30; short on bearish cross with RSI
    below 70. High-volume bars set take-profit and stop to close; force exit after 15
    bars; EMA34 trailing stop. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-18: advance indicators before exit checks; entry bar counts toward hold.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal (or a signal on a bar whose exit just
    closed the position) closes reduce-only first and defers the entry until
    ``on_position_closed`` proves the account flat with no pending orders; it never opens
    while the old position is live. The volume bracket and EMA34 stop are re-anchored to
    the latest close/EMA, so an added ``stop_loss_pct`` loss exit (not in the source)
    measured from the actual average entry price is checked on every completed bar, also
    after a restart; a hit cancels open orders and latches reduce-only closing until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaCrossRsiVolumeHoldFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_length >= config.ema_slow_length:
            raise ValueError("ema_fast_length must be less than ema_slow_length")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_length))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_length))
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_ma_length))
        self._prev_fast = 0.0
        self._prev_slow = 0.0
        self._bars_since_entry = 0
        self._bracket_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        signals = self._advance(bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        closing = False

        if in_position:
            self._bars_since_entry += 1
            ema_fast = float(self._ema_fast.value) if self._ema_fast.initialized else close
            if self._bracket_price > 0.0:
                level = self._bracket_price
                if is_long and (low <= level or high >= level):
                    self._close_position(trade_id)
                    is_long = is_short = False
                    closing = True
                elif is_short and (high >= level or low <= level):
                    self._close_position(trade_id)
                    is_long = is_short = False
                    closing = True
            if is_long and low <= ema_fast:
                self._close_position(trade_id)
                is_long = is_short = False
                closing = True
            elif is_short and high >= ema_fast:
                self._close_position(trade_id)
                is_long = is_short = False
                closing = True
            if is_long or is_short:
                if self._bars_since_entry >= int(self.config.max_hold_bars):
                    self._close_position(trade_id)
                    is_long = is_short = False
                    closing = True

        volume = bar.volume.as_double()
        avg_volume = self._avg_volume()
        high_volume = (
            avg_volume is not None
            and volume > float(self.config.volume_spike_mult) * avg_volume
        )
        if (is_long or is_short) and high_volume:
            self._bracket_price = close
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and not is_long:
            side = OrderSide.BUY
            opposite = is_short
        elif short_sig and not is_short:
            side = OrderSide.SELL
            opposite = is_long
        else:
            return
        if opposite or closing:
            # Close first; open only once actually flat with nothing pending.
            self._deferred_entry = (side, close)
            if opposite:
                self._close_position(trade_id)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, price: float) -> None:
        if self._enter(side, price):
            self._bars_since_entry = 1
            self._bracket_price = 0.0

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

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
        self._bars_since_entry = 0
        self._bracket_price = 0.0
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

    def _avg_volume(self) -> float | None:
        if len(self._volumes) < self._volumes.maxlen:
            return None
        return sum(self._volumes) / len(self._volumes)

    def _close_position(self, trade_id: InstrumentId) -> None:
        self.close_all_positions(trade_id, reduce_only=True)
        self._bars_since_entry = 0
        self._bracket_price = 0.0

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._volumes.append(bar.volume.as_double())
        if not (
            self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
        ):
            return None
        fast = float(self._ema_fast.value)
        slow = float(self._ema_slow.value)
        rsi_val = float(self._rsi.value) * 100.0
        long_sig = (
            _crossed_over(self._prev_fast, self._prev_slow, fast, slow)
            and rsi_val > float(self.config.rsi_long_floor)
        )
        short_sig = (
            _crossed_under(self._prev_fast, self._prev_slow, fast, slow)
            and rsi_val < float(self.config.rsi_short_ceiling)
        )
        self._prev_fast, self._prev_slow = fast, slow
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._volumes.clear()
        self._bars_since_entry = 0
        self._bracket_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
