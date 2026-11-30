from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-moving-average-reversal"


class DualMovingAverageReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    move_limit: PositiveFloat = 70.0
    ma_length: PositiveInt = 200
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


@dataclass(frozen=True)
class _Signals:
    """Signal values produced from one completed source bar."""

    enter_long: bool
    exit_long: bool
    enter_short: bool
    exit_short: bool


class DualMovingAverageReversal(Strategy):
    """Three-candle mean-reversion strategy with an SMA short filter.

    The FMZ source evaluates completed 5-minute bars. Three bearish bars and a
    large bearish body trigger a long entry. Three non-bearish bars and a large
    bullish body trigger a short entry only below the current SMA. Positions
    close when the close crosses the previous bar's high or low.

    Strategy Refactor V3 (2026-09-25): openings use the shared managed capital
    fraction with the Runtime exposure snapshot; a reversal closes reduce-only
    first and opens only in ``on_position_closed`` once flat with no pending
    orders. An added ``stop_loss_pct`` stop from the actual average fill is
    checked on completed bars and latches a reduce-only close until flat.
    """

    def __init__(self, config: DualMovingAverageReversalConfig) -> None:
        super().__init__(config)
        if config.move_limit > 100.0:
            raise ValueError("move_limit must be <= 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sma = SimpleMovingAverage(int(config.ma_length))
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=3)
        self._exit_pending = False
        self._pending_entry: OrderSide | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        warmup_start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=warmup_start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._feed_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        signals = self._feed_bar(bar)
        close = bar.close.as_double()
        self._last_close = close
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry = None
        if self._risk_exit_or_latch(bar):
            return
        if signals is None or self._has_pending():
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        closing = False
        if is_long and signals.exit_long:
            closing = True
            is_long = False
        elif is_short and signals.exit_short:
            closing = True
            is_short = False

        side: OrderSide | None = None
        if signals.enter_long and not is_long:
            side = OrderSide.BUY
        elif signals.enter_short and not is_short:
            side = OrderSide.SELL
        if side is not None:
            self._target(side, close, in_position=in_position)
        elif closing:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _feed_bar(self, bar: Bar) -> _Signals | None:
        """Update bar state and return signals for the completed bar."""

        current = (
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        self._sma.update_raw(current[3])
        self._bars.append(current)
        if len(self._bars) < 3:
            return None
        sma = float(self._sma.value) if self._sma.initialized else None
        return self._evaluate_signals(tuple(self._bars), sma, float(self.config.move_limit))

    @staticmethod
    def _evaluate_signals(
        bars: tuple[tuple[float, float, float, float], ...],
        sma: float | None,
        move_limit: float,
    ) -> _Signals:
        """Return Pine-equivalent signals for three OHLC tuples in time order."""

        if len(bars) != 3:
            raise ValueError("exactly three bars are required")
        down = tuple(open_price > close for open_price, _, _, close in bars)
        open_price, high, low, close = bars[-1]
        price_range = 0.001 + high - low
        big_down = (open_price - close) / price_range > move_limit / 100.0
        big_up = (close - open_price) / price_range > move_limit / 100.0
        previous_high = bars[-2][1]
        previous_low = bars[-2][2]
        return _Signals(
            enter_long=all(down) and big_down,
            exit_long=close > previous_high,
            enter_short=not any(down) and big_up and sma is not None and close < sma,
            exit_short=close < previous_low,
        )

    def _risk_exit_or_latch(self, bar: Bar) -> bool:
        """Run the percent stop and the persistent exit latch; return True when handled."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending or self._stop_breached(bar, is_long=is_long, is_short=is_short):
            self._latch_risk_exit(is_long or is_short)
            return True
        return False

    def _stop_breached(self, bar: Bar, *, is_long: bool, is_short: bool) -> bool:
        """Return whether a completed bar traded through the percent stop of the actual fill."""
        if not is_long and not is_short:
            return False
        average = self._average_entry()
        if average is None:
            # Position without a known fill (restart/external): exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _latch_risk_exit(self, in_position: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _target(self, side: OrderSide, price: float, *, in_position: bool) -> None:
        """Close-then-open: an opposite position is closed reduce-only before any opening."""
        if in_position:
            self._pending_entry = side
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        self._pending_entry = None
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Open a deferred reversal only once the account is flat with no pending orders."""
        side = self._pending_entry
        if side is None or self._exit_pending or self._last_close is None:
            return
        if (
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
            or self._has_pending()
        ):
            return
        self._pending_entry = None
        self._enter(side, self._last_close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
        self._exit_pending = False
        self._pending_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
