from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "momentum-dual-moving-average"


@dataclass(frozen=True)
class PriceChannelSignal:
    """Return completed-bar entries and position-specific source exits."""

    long_entry: bool
    short_entry: bool
    exit_long: bool
    exit_short: bool
    channel_high: float
    channel_low: float
    channel_center: float
    fast_rsi: float
    average_body: float


class PriceChannelModel:
    """Evaluate the source price channel, candle, RSI, and exit expressions."""

    def __init__(
        self,
        channel_period: int = 30,
        use_trend_entry: bool = True,
        use_counter_trend_entry: bool = True,
        use_rsi_entry: bool = True,
    ) -> None:
        if channel_period < 2:
            raise ValueError("channel_period must be at least 2")
        self.channel_period = channel_period
        self.use_trend_entry = use_trend_entry
        self.use_counter_trend_entry = use_counter_trend_entry
        self.use_rsi_entry = use_rsi_entry
        self._closes: deque[float] = deque(maxlen=channel_period)
        self._candle_directions: deque[int] = deque(maxlen=2)
        self._bodies: deque[float] = deque(maxlen=10)
        self._previous_close: float | None = None
        self._rsi_gains: list[float] = []
        self._rsi_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, open_price: float, high: float, low: float, close: float) -> PriceChannelSignal | None:
        """Append one completed OHLC bar and return a signal after full warm-up."""
        if high < max(open_price, close) or low > min(open_price, close):
            raise ValueError("bar prices are inconsistent")

        if self._previous_close is not None:
            change = close - self._previous_close
            self._update_rsi(max(change, 0.0), max(-change, 0.0))
        self._previous_close = close
        self._closes.append(close)
        direction = 1 if close > open_price else -1 if close < open_price else 0
        self._candle_directions.append(direction)
        body = abs(close - open_price)
        self._bodies.append(body)

        if (
            len(self._closes) < self.channel_period
            or len(self._candle_directions) < 2
            or len(self._bodies) < 10
            or self._average_gain is None
            or self._average_loss is None
        ):
            return None

        channel_high = max(self._closes)
        channel_low = min(self._closes)
        center = (channel_high + channel_low) / 2.0
        red_bars = tuple(self._candle_directions) == (-1, -1)
        green_bars = tuple(self._candle_directions) == (1, 1)
        fast_rsi = self._current_rsi()
        average_body = sum(self._bodies) / len(self._bodies)

        trend_long = red_bars and close > center and self.use_trend_entry
        trend_short = green_bars and close < center and self.use_trend_entry
        counter_long = close <= channel_low and close < open_price and self.use_counter_trend_entry
        counter_short = close >= channel_high and close > open_price and self.use_counter_trend_entry
        rsi_long = fast_rsi < 25.0 and close > center and self.use_rsi_entry
        rsi_short = fast_rsi > 75.0 and close < center and self.use_rsi_entry

        return PriceChannelSignal(
            long_entry=trend_long or counter_long or rsi_long,
            short_entry=trend_short or counter_short or rsi_short,
            exit_long=close > open_price and body > average_body / 2.0,
            exit_short=close < open_price and body > average_body / 2.0,
            channel_high=channel_high,
            channel_low=channel_low,
            channel_center=center,
            fast_rsi=fast_rsi,
            average_body=average_body,
        )

    def _update_rsi(self, gain: float, loss: float) -> None:
        """Apply Pine rma smoothing with a two-change arithmetic seed."""
        if self._average_gain is None or self._average_loss is None:
            self._rsi_gains.append(gain)
            self._rsi_losses.append(loss)
            if len(self._rsi_gains) == 2:
                self._average_gain = sum(self._rsi_gains) / 2.0
                self._average_loss = sum(self._rsi_losses) / 2.0
            return
        self._average_gain = (self._average_gain + gain) / 2.0
        self._average_loss = (self._average_loss + loss) / 2.0

    def _current_rsi(self) -> float:
        assert self._average_gain is not None
        assert self._average_loss is not None
        if self._average_loss == 0.0:
            return 100.0
        if self._average_gain == 0.0:
            return 0.0
        relative_strength = self._average_gain / self._average_loss
        return 100.0 - (100.0 / (1.0 + relative_strength))

    def reset(self) -> None:
        """Restore all rolling state to its pre-data values."""
        self.__init__(
            self.channel_period,
            self.use_trend_entry,
            self.use_counter_trend_entry,
            self.use_rsi_entry,
        )


class MomentumDualMovingAverageStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 433968 configuration with representable source defaults."""

    instrument_id: InstrumentId
    bar_type: BarType
    enable_long: bool = True
    enable_short: bool = True
    use_trend_entry: bool = True
    use_counter_trend_entry: bool = True
    use_rsi_entry: bool = True
    channel_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 1
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.13


class MomentumDualMovingAverageStrategy(Strategy):
    """Trade the source channel, two-candle, and fast-RSI signals.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (the legacy percent-of-balance lot maps
    to ``leverage x order_fraction``). A reversal closes the old side reduce-only first
    and opens the new side only from ``on_position_closed`` once flat with no pending
    orders. The source has no loss exit, so a ``stop_loss_pct`` stop from the actual
    average fill (``avg_px_open``) is checked on every completed bar; it cancels open
    orders and closes reduce-only, latching until actually flat with nothing pending.
    A net position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, avg_px_open stop and exit latch.
    """

    def __init__(self, config: MomentumDualMovingAverageStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.model = PriceChannelModel(
            config.channel_period,
            config.use_trend_entry,
            config.use_counter_trend_entry,
            config.use_rsi_entry,
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._advance(data)

    def _advance(self, bar: Bar) -> PriceChannelSignal | None:
        return self.model.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signal = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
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
        if signal is None or bar.ts_event < self.config.trade_start_ns or self._has_pending():
            return
        if is_long and signal.exit_long:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if is_short and signal.exit_short:
            self.close_all_positions(trade_id, reduce_only=True)
            return
        close = bar.close.as_double()
        if signal.long_entry:
            self._handle_entry(OrderSide.BUY, self.config.enable_long, is_long, is_short, close)
        elif signal.short_entry:
            self._handle_entry(OrderSide.SELL, self.config.enable_short, is_short, is_long, close)

    def _handle_entry(
        self, side: OrderSide, enabled: bool, same_side: bool, opposite: bool, close: float,
    ) -> None:
        """Close an opposite position and enter only when its source side is enabled."""
        if same_side:
            return
        if opposite:
            if enabled:
                # Close first; the new side opens only once flat (on_position_closed).
                self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if enabled:
            self._enter(side, close)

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
            ),
        )

    def _qty(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.model.reset()
        self._exit_pending = False
        self._deferred_entry = None
