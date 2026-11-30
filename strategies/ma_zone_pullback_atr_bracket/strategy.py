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
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ma-zone-pullback-atr-bracket"


class MaZonePullbackAtrBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    sma_short_length: PositiveInt = 20
    sma_mid_length: PositiveInt = 60
    sma_long_length: PositiveInt = 120
    atr_length: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 3.0
    atr_trail_mult: PositiveFloat = 2.0
    vol_length: PositiveInt = 20
    vol_threshold: PositiveFloat = 1.5
    warmup_days: PositiveInt = 200
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MaZonePullbackAtrBracket(Strategy):
    """MA dense-zone breakout pullback with volume filter and ATR exits.

    FMZ index 3860 (Multi-MA-Trend-Breakout-Pullback-System-with-ATR-Dynamic-Stop-Loss.md).
    Long when prior bar ``crossover(close, maMax)`` and pullback into SMA20/60 zone with
    SMA60>SMA120 and volume spike; symmetric short. ATR stop from entry and trailing
    floor from close refreshed each bar. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3: opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (legacy
    ``notional_fraction`` 0.30 maps to ``order_fraction`` 0.30 at venue leverage 1).
    The ATR stop is anchored to the actual average entry of the strategy position and
    rebuilt every bar (restart-safe); a stop/trail breach, a position without a
    strategy position record, or missing ATR levels cancels open orders and closes
    reduce-only through a persistent latch until actually flat with nothing pending,
    with no entry on that path. An opposite signal closes reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exit latch and
    close-then-open flip.
    """

    def __init__(self, config: MaZonePullbackAtrBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.atr_stop_mult < 0.1:
            raise ValueError("atr_stop_mult must be at least 0.1")
        lengths = (config.sma_short_length, config.sma_mid_length, config.sma_long_length)
        if not all(lengths[i] < lengths[i + 1] for i in range(len(lengths) - 1)):
            raise ValueError("SMA lengths must be strictly increasing")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma_short = SimpleMovingAverage(int(config.sma_short_length))
        self._sma_mid = SimpleMovingAverage(int(config.sma_mid_length))
        self._sma_long = SimpleMovingAverage(int(config.sma_long_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._vol_window: deque[float] = deque(maxlen=int(config.vol_length))
        self._prev_close: float | None = None
        self._prev_break_up = False
        self._prev_break_down = False
        self._stop_price = 0.0
        self._trail_floor = 0.0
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

        trade_id = self.config.instrument_id
        if self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id):
            # Source order: exit levels use the indicators before this bar's update.
            self._refresh_exits(bar)
        long_sig, short_sig = self._advance(bar, trade=True)
        self._trade(bar, long_sig, short_sig)

    def _trade(self, bar: Bar, long_signal: bool, short_signal: bool) -> None:
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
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
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_exits()
        if self._deferred_entry is None:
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
        """ATR stop from the actual average entry and close trailing floor (source levels)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions or self._stop_price <= 0.0 or self._trail_floor <= 0.0:
            # No strategy position record or no ATR levels: exit rather than hold unprotected.
            return True
        if is_long:
            return low <= self._effective_stop_long()
        return high >= self._effective_stop_short()

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        prev_close = self._prev_close

        self._sma_short.update_raw(close)
        self._sma_mid.update_raw(close)
        self._sma_long.update_raw(close)
        self._atr.handle_bar(bar)
        self._vol_window.append(volume)

        long_sig = short_sig = False
        if (
            self._sma_short.initialized
            and self._sma_mid.initialized
            and self._sma_long.initialized
            and self._atr.initialized
            and len(self._vol_window) >= int(self.config.vol_length)
            and prev_close is not None
        ):
            sma_short = float(self._sma_short.value)
            sma_mid = float(self._sma_mid.value)
            sma_long = float(self._sma_long.value)
            ma_max = max(sma_short, sma_mid)
            ma_min = min(sma_short, sma_mid)
            trend_up = sma_mid > sma_long
            trend_down = sma_mid < sma_long
            vol_avg = sum(self._vol_window) / len(self._vol_window)
            vol_ok = volume > vol_avg * float(self.config.vol_threshold)

            break_up = prev_close <= ma_max and close > ma_max
            break_down = prev_close >= ma_min and close < ma_min
            if trade:
                pullback_up = (
                    prev_close <= ma_max
                    and prev_close >= ma_min
                    and close >= ma_min
                    and trend_up
                    and vol_ok
                )
                pullback_down = (
                    prev_close >= ma_min
                    and prev_close <= ma_max
                    and close <= ma_max
                    and trend_down
                    and vol_ok
                )
                long_sig = self._prev_break_up and pullback_up
                short_sig = self._prev_break_down and pullback_down
            self._prev_break_up = break_up
            self._prev_break_down = break_down

        self._prev_close = close
        return long_sig, short_sig

    def _refresh_exits(self, bar: Bar) -> None:
        if not self._atr.initialized:
            return
        close = bar.close.as_double()
        atr = float(self._atr.value)
        entry = self._entry_price()
        if entry is None:
            return
        stop_frac = float(self.config.atr_stop_mult) * atr / close
        trail_frac = float(self.config.atr_trail_mult) * atr / close
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._stop_price = entry * (1.0 - stop_frac)
            self._trail_floor = close * (1.0 - trail_frac)
        else:
            self._stop_price = entry * (1.0 + stop_frac)
            self._trail_floor = close * (1.0 + trail_frac)

    def _effective_stop_long(self) -> float:
        return max(self._stop_price, self._trail_floor)

    def _effective_stop_short(self) -> float:
        return min(self._stop_price, self._trail_floor)

    def _entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _clear_exits(self) -> None:
        self._stop_price = 0.0
        self._trail_floor = 0.0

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

    def _qty(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._sma_short.reset()
        self._sma_mid.reset()
        self._sma_long.reset()
        self._atr.reset()
        self._vol_window.clear()
        self._prev_close = None
        self._prev_break_up = False
        self._prev_break_down = False
        self._clear_exits()
        self._exit_pending = False
        self._deferred_entry = None
