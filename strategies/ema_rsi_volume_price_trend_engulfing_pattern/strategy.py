from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-rsi-volume-price-trend-engulfing-pattern"


class EmaRsiVolumePriceTrendEngulfingPatternStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    """Configuration for the EMA, volume-price, and engulfing strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 8
    slow_ema_period: PositiveInt = 20
    divergence_period: PositiveInt = 6
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class EmaRsiVolumePriceTrendEngulfingPatternStrategy(Strategy):
    """Trade EMA crosses and volume-price divergences on completed hourly bars.

    The FMZ source calculates a 14-period stochastic value but never consumes
    it. This port intentionally leaves that dead calculation out of the signal
    path. An engulfing candle opposite to the open position closes it.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot; ``order_fraction`` replaces the source's fixed one-unit
    quantity (1 BTC at the 2026-05-22..2026-08-20 median daily close 63924.6 USDT on
    100000 USDT). An opposite entry closes the open position reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price, then
    latches (cancel open orders, keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: EmaRsiVolumePriceTrendEngulfingPatternStrategyConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        window_size = config.divergence_period + 1
        self._lows: deque[float] = deque(maxlen=window_size)
        self._highs: deque[float] = deque(maxlen=window_size)
        self._volume_price: deque[float] = deque(maxlen=window_size)
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._bullish_engulfing_count = 0
        self._bearish_engulfing_count = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_signal, sell_signal, bullish_engulfing, bearish_engulfing = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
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

        # Pine submits the short entry after the long entry when both signals fire.
        entry_side = OrderSide.SELL if sell_signal else OrderSide.BUY if buy_signal else None
        if (entry_side == OrderSide.BUY and not is_long) or (
            entry_side == OrderSide.SELL and not is_short
        ):
            if in_position:
                # Close the opposite position first; open only once actually flat.
                self._deferred_entry = (entry_side, close)
                self.close_all_positions(trade_id, reduce_only=True)
                return
            self._enter(entry_side, close)
            return

        # These conditions preserve both the immediate and counted Pine exits.
        close_long = bearish_engulfing or self._bearish_engulfing_count == 2
        close_short = bullish_engulfing or self._bullish_engulfing_count == 2
        if (is_long and close_long) or (is_short and close_short):
            self.close_all_positions(trade_id, reduce_only=True)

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
        """Loss exit from the actual average fill; rebuilt from the cache after a restart."""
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

    def _advance(self, bar: Bar) -> tuple[bool, bool, bool, bool]:
        """Update bar state and return buy, sell, bullish, and bearish flags."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume_price = bar.volume.as_double() / close
        previous_fast = self.fast_ema.value if self.fast_ema.initialized else None
        previous_slow = self.slow_ema.value if self.slow_ema.initialized else None

        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self._lows.append(low)
        self._highs.append(high)
        self._volume_price.append(volume_price)

        bullish_engulfing, bearish_engulfing = self._engulfing_flags(open_price, close)
        self._bullish_engulfing_count = (
            self._bullish_engulfing_count + 1 if bullish_engulfing else 0
        )
        self._bearish_engulfing_count = (
            self._bearish_engulfing_count + 1 if bearish_engulfing else 0
        )
        self._previous_open = open_price
        self._previous_close = close

        if previous_fast is None or previous_slow is None:
            return False, False, bullish_engulfing, bearish_engulfing

        crossed_up, crossed_down = self._cross_flags(
            previous_fast,
            previous_slow,
            self.fast_ema.value,
            self.slow_ema.value,
        )
        bullish_divergence, bearish_divergence = self._divergence_flags()
        return (
            bullish_divergence or crossed_up,
            bearish_divergence or crossed_down,
            bullish_engulfing,
            bearish_engulfing,
        )

    def _divergence_flags(self) -> tuple[bool, bool]:
        """Return Pine-compatible bullish and bearish divergence flags."""
        required = self.config.divergence_period + 1
        if len(self._lows) < required:
            return False, False
        recent_lows = list(self._lows)[-self.config.divergence_period :]
        recent_highs = list(self._highs)[-self.config.divergence_period :]
        recent_volume_price = list(self._volume_price)[-self.config.divergence_period :]
        # The recent window is contained in the longer window. The source's
        # strict comparisons therefore make both divergence flags impossible.
        bullish = min(recent_lows) < min(self._lows) and (
            self._volume_price[-1] > min(recent_volume_price)
        )
        bearish = max(recent_highs) > max(self._highs) and (
            self._volume_price[-1] < max(recent_volume_price)
        )
        return bullish, bearish

    @staticmethod
    def _cross_flags(
        previous_fast: float,
        previous_slow: float,
        current_fast: float,
        current_slow: float,
    ) -> tuple[bool, bool]:
        """Return `(crossed_up, crossed_down)` using the source inequalities."""
        crossed_up = current_fast > current_slow and previous_fast <= previous_slow
        crossed_down = current_fast < current_slow and previous_fast >= previous_slow
        return crossed_up, crossed_down

    def _engulfing_flags(self, open_price: float, close: float) -> tuple[bool, bool]:
        """Return `(bullish_engulfing, bearish_engulfing)` for the current bar."""
        if self._previous_open is None or self._previous_close is None:
            return False, False
        bullish = (
            close > open_price
            and self._previous_close < self._previous_open
            and close > self._previous_open
            and open_price < self._previous_close
        )
        bearish = (
            close < open_price
            and self._previous_close > self._previous_open
            and close < self._previous_open
            and open_price > self._previous_close
        )
        return bullish, bearish

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            )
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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self._lows.clear()
        self._highs.clear()
        self._volume_price.clear()
        self._previous_open = None
        self._previous_close = None
        self._bullish_engulfing_count = 0
        self._bearish_engulfing_count = 0
        self._exit_pending = False
        self._deferred_entry = None
