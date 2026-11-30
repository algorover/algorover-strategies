from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "keltner-engulfing-volume-bracket"


class KeltnerEngulfingVolumeBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 20
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    volume_length: PositiveInt = 20
    stop_atr_mult: PositiveFloat = 1.5
    take_profit_atr_mult: PositiveFloat = 2.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KeltnerEngulfingVolumeBracket(Strategy):
    """Keltner breakout with engulfing pattern, volume filter, and ATR brackets.

    FMZ index 4245 (Multi-Technical-Indicator-Trend-Following-Channel-Breakout-
    Trading-Strategy-with-Candlestick-Pattern-Filtering-System.md). Long on close
    above upper band with volume above SMA and bullish engulfing; short mirrored.
    ``strategy.exit`` at 1.5×ATR stop and 2×ATR take-profit; the ATR distance is
    frozen at the signal bar. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot (replaces Pine default qty). The
    ATR stop/target distances are applied to the actual average entry price of the
    cached position; a breach cancels open orders and closes reduce-only through a
    persistent latch until actually flat with nothing pending, with no entry on that
    path. A position without a recorded entry ATR (e.g. after a restart) or without a
    strategy position record is closed through the same latch. An opposite signal
    closes reduce-only first and defers the new entry until ``on_position_closed``
    proves the account flat with no pending orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg-fill ATR brackets,
    exit latch and close-then-open flip.
    """

    def __init__(self, config: KeltnerEngulfingVolumeBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not config.stop_atr_mult >= 0.1:
            raise ValueError("stop_atr_mult must be >= 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._last_atr: float | None = None
        self._entry_atr: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        state = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        exit_hit = in_position and self._bracket_hit(high, low, is_long=is_long)
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False

        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        atr = self._last_atr
        if atr is None or atr <= 0.0:
            return

        if state["long_signal"] and self.config.allow_long and not is_long:
            self._stage(OrderSide.BUY, close, atr, opposite_open=is_short)
        elif state["short_signal"] and self.config.allow_short and not is_short:
            self._stage(OrderSide.SELL, close, atr, opposite_open=is_long)

    def _stage(self, side: OrderSide, price: float, atr: float, *, opposite_open: bool) -> None:
        if opposite_open:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price, atr)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price, atr)

    def _open(self, side: OrderSide, price: float, atr: float) -> None:
        if self._enter(side, price):
            self._entry_atr = atr

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price, atr)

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
        self._entry_atr = None
        return False

    def _bracket_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """ATR stop/target from the actual average fill; restart-safe entry price from cache."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._entry_atr is None or self._entry_atr <= 0.0:
            # No strategy position record or no recorded ATR distance: exit rather than
            # hold the position unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        stop_distance = float(self.config.stop_atr_mult) * self._entry_atr
        target_distance = float(self.config.take_profit_atr_mult) * self._entry_atr
        if is_long:
            return low <= entry - stop_distance or high >= entry + target_distance
        return high >= entry + stop_distance or low <= entry - target_distance

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close

        self._ema.update_raw(close)
        self._atr.handle_bar(bar)
        self._volumes.append(volume)

        if (
            prev_open is None
            or prev_close is None
            or not self._ema.initialized
            or not self._atr.initialized
            or len(self._volumes) < int(self.config.volume_length)
        ):
            self._prev_open = open_
            self._prev_close = close
            return None

        ema = float(self._ema.value)
        atr = float(self._atr.value)
        upper = ema + float(self.config.atr_multiplier) * atr
        lower = ema - float(self.config.atr_multiplier) * atr
        vol_avg = sum(self._volumes) / len(self._volumes)
        volume_above = volume > vol_avg

        bullish_engulfing = (
            close > open_
            and prev_open > prev_close
            and close > prev_open
            and open_ < prev_close
        )
        bearish_engulfing = (
            close < open_
            and prev_open < prev_close
            and close < prev_open
            and open_ > prev_close
        )

        self._prev_open = open_
        self._prev_close = close
        if trade:
            self._last_atr = atr

        if not trade:
            return None
        return {
            "long_signal": close > upper and volume_above and bullish_engulfing,
            "short_signal": close < lower and volume_above and bearish_engulfing,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
        self._ema.reset()
        self._atr.reset()
        self._volumes.clear()
        self._prev_open = None
        self._prev_close = None
        self._last_atr = None
        self._entry_atr = None
        self._exit_pending = False
        self._deferred_entry = None
