from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import fmean
from statistics import pstdev

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "moving-average-bollinger-breakout"


class MovingAverageBollingerBreakoutStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the source-compatible RSI, Bollinger, and channel strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    oversold: float = 30.0
    overbought: float = 70.0
    bollinger_length: PositiveInt = 20
    bollinger_multiplier: PositiveFloat = 2.0
    direction: int = 0
    macd_fast_length: PositiveInt = 12
    macd_slow_length: PositiveInt = 26
    macd_signal_length: PositiveInt = 9
    consecutive_bars_up: PositiveInt = 3
    consecutive_bars_down: PositiveInt = 3
    channel_length: PositiveInt = 5
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 6
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.01860175
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.023


class MovingAverageBollingerBreakoutStrategy(Strategy):
    """Trade the FMZ bar-close signals and persistent channel breakouts.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    1-unit trade size that was doubled on a netting reversal). The position direction is
    read from the portfolio. An opposite signal closes reduce-only first and opens the new
    side only in ``on_position_closed`` once flat with nothing pending. The source has no
    loss exit, so ``stop_loss_pct`` closes when a completed bar breaches that distance from
    the actual average entry (also after a restart); a net position without a strategy
    position record is closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: MovingAverageBollingerBreakoutStrategyConfig) -> None:
        super().__init__(config)
        if config.direction not in (-1, 0, 1):
            raise ValueError("direction must be -1, 0, or 1")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be below overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self._closes: deque[float] = deque()
        self._highs: deque[float] = deque(maxlen=config.channel_length)
        self._lows: deque[float] = deque(maxlen=config.channel_length)
        self._previous_rsi: float | None = None
        self._previous_lower: float | None = None
        self._previous_upper: float | None = None
        self._pending_channel_high: float | None = None
        self._pending_channel_low: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_state(data, allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        direction = self._update_state(bar, allow_entry=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if direction is None or self._has_pending():
            return
        position = 1 if is_long else -1 if is_short else 0
        self._apply_direction(direction, bar.close.as_double(), position=position)

    def _update_state(self, bar: Bar, *, allow_entry: bool) -> int | None:
        """Update source indicators and return the final direction produced by the bar."""
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        channel_direction = self._channel_breakout_direction(
            open_price=open_price,
            high=high,
            low=low,
            long_stop=self._pending_channel_high,
            short_stop=self._pending_channel_low,
        )

        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        rsi = self._wilder_rsi(tuple(self._closes), self.config.rsi_length)
        lower, upper = self._bollinger_bounds(
            tuple(self._closes),
            self.config.bollinger_length,
            self.config.bollinger_multiplier,
        )

        directions = self._close_signal_directions(
            previous_rsi=self._previous_rsi,
            current_rsi=rsi,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
            previous_close=self._closes[-2] if len(self._closes) >= 2 else None,
            current_close=close,
            previous_lower=self._previous_lower,
            current_lower=lower,
            previous_upper=self._previous_upper,
            current_upper=upper,
        )
        if channel_direction != 0:
            directions.insert(0, channel_direction)

        self._previous_rsi = rsi
        self._previous_lower = lower
        self._previous_upper = upper
        if len(self._highs) == self.config.channel_length:
            tick = self.instrument.price_increment.as_double() if self.instrument is not None else 0.0
            self._pending_channel_high = max(self._highs) + tick
            self._pending_channel_low = min(self._lows) - tick

        if allow_entry and directions:
            return directions[-1]
        return None

    def _apply_direction(self, requested_direction: int, price: float, *, position: int) -> None:
        """Apply Pine entry restrictions; reverse by closing first, then opening once flat."""
        allowed = self.config.direction
        if allowed != 0 and requested_direction != allowed:
            if position == -requested_direction:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if requested_direction == position:
            return
        side = OrderSide.BUY if requested_direction == 1 else OrderSide.SELL
        if position == -requested_direction:
            self._flip(side, price)
        else:
            self._enter(side, price)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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

    @staticmethod
    def _wilder_rsi(closes: tuple[float, ...], length: int) -> float | None:
        """Return TradingView-style Wilder RSI for the supplied bounded close history."""
        if len(closes) <= length:
            return None
        changes = [current - previous for previous, current in zip(closes, closes[1:])]
        gains = [max(change, 0.0) for change in changes]
        losses = [max(-change, 0.0) for change in changes]
        average_gain = fmean(gains[:length])
        average_loss = fmean(losses[:length])
        for gain, loss in zip(gains[length:], losses[length:]):
            average_gain = (average_gain * (length - 1) + gain) / length
            average_loss = (average_loss * (length - 1) + loss) / length
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    @staticmethod
    def _bollinger_bounds(
        closes: tuple[float, ...],
        length: int,
        multiplier: float,
    ) -> tuple[float | None, float | None]:
        """Return population-deviation Bollinger bounds, or two missing values."""
        if len(closes) < length:
            return None, None
        window = closes[-length:]
        basis = fmean(window)
        deviation = multiplier * pstdev(window)
        return basis - deviation, basis + deviation

    @staticmethod
    def _close_signal_directions(
        *,
        previous_rsi: float | None,
        current_rsi: float | None,
        oversold: float,
        overbought: float,
        previous_close: float | None,
        current_close: float,
        previous_lower: float | None,
        current_lower: float | None,
        previous_upper: float | None,
        current_upper: float | None,
    ) -> list[int]:
        """Return source-ordered RSI and Bollinger entry directions."""
        directions: list[int] = []
        if previous_rsi is not None and current_rsi is not None:
            if previous_rsi <= oversold < current_rsi:
                directions.append(1)
            if previous_rsi >= overbought > current_rsi:
                directions.append(-1)
        if previous_close is not None and previous_lower is not None and current_lower is not None:
            if previous_close <= previous_lower and current_close > current_lower:
                directions.append(1)
        if previous_close is not None and previous_upper is not None and current_upper is not None:
            if previous_close >= previous_upper and current_close < current_upper:
                directions.append(-1)
        return directions

    @staticmethod
    def _channel_breakout_direction(
        *,
        open_price: float,
        high: float,
        low: float,
        long_stop: float | None,
        short_stop: float | None,
    ) -> int:
        """Return the final channel direction using Pine's historical intrabar path."""
        if long_stop is None or short_stop is None:
            return 0
        long_hit = high >= long_stop
        short_hit = low <= short_stop
        if long_hit and short_hit:
            return -1 if abs(open_price - high) < abs(open_price - low) else 1
        if long_hit:
            return 1
        if short_hit:
            return -1
        return 0

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
        self._previous_rsi = None
        self._previous_lower = None
        self._previous_upper = None
        self._pending_channel_high = None
        self._pending_channel_low = None
        self._exit_pending = False
        self._deferred_entry = None
