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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-stoch-zone-trend-trail-flip"


class SmaStochZoneTrendTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    zone_length: PositiveInt = 20
    hard_stop_pct: PositiveFloat = 0.0005
    sma_fast: PositiveInt = 19
    sma_slow: PositiveInt = 74
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStochZoneTrendTrailFlip(Strategy):
    """SMA zone cross with three-candle trend trailing stops.

    FMZ index 4190 — Multi-SMA-and-Stochastic-Combined-Trend-Following-Trading-Strategy.md.
    Long on ``crossover(close, sma74)`` with close above the 75% zone; short on
    ``crossunder`` below the 25% zone. Hard stop from Pine 50 ticks × tickSize 1
    converted to ``hard_stop_pct=0.0005`` for BTC-scale perps; trailing stop follows
    bar low/high while a three-candle trend persists. Source ``period: 4h`` →
    ``4-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side (with its source hard stop
    from the signal close) only in ``on_position_closed`` once flat with nothing pending.
    The source hard/trailing stop is the loss exit; after a restart without stop state it
    is rebuilt from the actual average entry, and a position without a strategy position
    record is closed. Every exit cancels open orders and latches reduce-only closes until
    flat with nothing pending.
    """

    def __init__(self, config: SmaStochZoneTrendTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.hard_stop_pct <= 0.5:
            raise ValueError("hard_stop_pct must be between 0.0001 and 0.5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        hist_cap = max(int(config.zone_length), int(config.sma_slow)) + 5
        self._highs: deque[float] = deque(maxlen=hist_cap)
        self._lows: deque[float] = deque(maxlen=hist_cap)
        self._closes: deque[float] = deque(maxlen=hist_cap)
        self._opens: deque[float] = deque(maxlen=3)
        self._sma_slow = SimpleMovingAverage(int(config.sma_slow))
        self._prev_close: float | None = None
        self._prev_sma_slow: float | None = None
        self._in_green_trend = False
        self._in_red_trend = False
        self._stop_level = 0.0
        self._x_mode = False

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
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if in_position and self._stop_level <= 0.0 and not self._restore_stop(is_long=is_long):
            # Net position without a strategy position record: exit rather than hold unprotected.
            self._clear_trade_state()
            self._latch_exit(True)
            return
        if state is None:
            return
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()

        if in_position:
            if self._in_green_trend or self._in_red_trend:
                self._x_mode = True
                if is_long:
                    self._stop_level = low
                else:
                    self._stop_level = high
            trend_active = self._in_green_trend or self._in_red_trend
            exit_long = is_long and (
                low <= self._stop_level or (self._x_mode and not trend_active)
            )
            exit_short = is_short and (
                high >= self._stop_level or (self._x_mode and not trend_active)
            )
            if exit_long or exit_short:
                self._clear_trade_state()
                self._latch_exit(True)
                return

        if self._has_pending():
            return
        side = None
        if state["buy"] and not is_long:
            side = OrderSide.BUY
        elif state["sell"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(side, close)

    def _open(self, side: OrderSide, close: float) -> None:
        """Source entry: order plus the hard stop from the signal close."""
        self._enter(side, close)
        hard = float(self.config.hard_stop_pct)
        self._stop_level = close * (1.0 - hard) if side == OrderSide.BUY else close * (1.0 + hard)
        self._x_mode = False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        self._opens.append(open_)
        self._sma_slow.update_raw(close)

        zone_len = int(self.config.zone_length)
        if len(self._highs) < zone_len or len(self._lows) < zone_len:
            return None
        h = max(list(self._highs)[-zone_len:])
        l = min(list(self._lows)[-zone_len:])
        price_range = h - l
        lvl4 = l + price_range * 0.75
        lvl2 = l + price_range * 0.25

        if len(self._opens) >= 3:
            three_green = all(
                self._closes[i] > self._opens[i] for i in (-1, -2, -3)
            )
            three_red = all(
                self._closes[i] < self._opens[i] for i in (-1, -2, -3)
            )
            if three_green:
                self._in_green_trend = True
                self._in_red_trend = False
            if three_red:
                self._in_red_trend = True
                self._in_green_trend = False
            is_green = close > open_
            is_red = close < open_
            if (self._in_green_trend and is_red) or (self._in_red_trend and is_green):
                self._in_green_trend = False
                self._in_red_trend = False

        if not self._sma_slow.initialized:
            self._prev_close = close
            self._prev_sma_slow = float(self._sma_slow.value) if self._sma_slow.initialized else None
            return None

        sma74 = float(self._sma_slow.value)
        prev_close = self._prev_close
        prev_sma = self._prev_sma_slow
        cross_up = (
            prev_close is not None
            and prev_sma is not None
            and prev_close <= prev_sma
            and close > sma74
        )
        cross_down = (
            prev_close is not None
            and prev_sma is not None
            and prev_close >= prev_sma
            and close < sma74
        )
        buy = cross_up and close > lvl4
        sell = cross_down and close < lvl2

        self._prev_close = close
        self._prev_sma_slow = sma74
        return {"buy": buy, "sell": sell}

    def _clear_trade_state(self) -> None:
        self._stop_level = 0.0
        self._x_mode = False

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _restore_stop(self, *, is_long: bool) -> bool:
        """Rebuild the source hard stop from the actual average entry after a restart."""
        entry = self._fill_price()
        if entry is None:
            return False
        hard = float(self.config.hard_stop_pct)
        self._stop_level = entry * (1.0 - hard) if is_long else entry * (1.0 + hard)
        self._x_mode = False
        return True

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
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._opens.clear()
        self._sma_slow.reset()
        self._prev_close = None
        self._prev_sma_slow = None
        self._in_green_trend = False
        self._in_red_trend = False
        self._clear_trade_state()
        self._exit_pending = False
        self._deferred_entry = None
