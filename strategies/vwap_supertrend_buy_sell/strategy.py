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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vwap-supertrend-buy-sell"


class SessionVwapState:
    """Track Pine-style session VWAP from price and bar volume."""

    _DAY_NS = 86_400_000_000_000

    def __init__(self) -> None:
        self.session: int | None = None
        self.price_volume = 0.0
        self.volume = 0.0

    def update(self, ts_event: int, price: float, volume: float) -> float | None:
        """Return the current session VWAP, or None before positive volume."""
        session = ts_event // self._DAY_NS
        if session != self.session:
            self.session = session
            self.price_volume = 0.0
            self.volume = 0.0
        self.price_volume += price * volume
        self.volume += volume
        if self.volume <= 0.0:
            return None
        return self.price_volume / self.volume

    def reset(self) -> None:
        """Clear the current session and accumulated values."""
        self.__init__()


class FmzSupertrendState:
    """Reproduce the custom ATR SuperTrend recurrence from FMZ 453226."""

    def __init__(self, period: int, multiplier: float) -> None:
        if period <= 0:
            raise ValueError("ATR period must be positive")
        if multiplier <= 0.0:
            raise ValueError("ATR multiplier must be positive")
        self.period = period
        self.multiplier = multiplier
        self.true_ranges: deque[float] = deque(maxlen=period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.trailing_up: float | None = None
        self.trailing_down: float | None = None
        self.trend: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float, int] | None:
        """Return ``(trend_line, trend)`` after the Wilder ATR is initialized."""
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )

        prior_close = self.previous_close
        prior_up = self.trailing_up
        prior_down = self.trailing_down
        prior_trend = self.trend
        self.previous_close = close

        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.period:
                return None
            self.atr = sum(self.true_ranges) / self.period
        else:
            self.atr = (self.atr * (self.period - 1) + true_range) / self.period

        middle = (high + low) / 2.0
        up = middle - self.multiplier * self.atr
        down = middle + self.multiplier * self.atr
        trailing_up = up
        trailing_down = down
        if prior_close is not None and prior_up is not None:
            trailing_up = max(up, prior_up) if prior_close > prior_up else up
        if prior_close is not None and prior_down is not None:
            trailing_down = min(down, prior_down) if prior_close < prior_down else down

        if prior_trend is None or prior_up is None or prior_down is None:
            trend = 1
        elif close > prior_down:
            trend = 1
        elif close < prior_up:
            trend = -1
        else:
            trend = prior_trend

        self.trailing_up = trailing_up
        self.trailing_down = trailing_down
        self.trend = trend
        return (trailing_up if trend == 1 else trailing_down), trend

    def reset(self) -> None:
        """Clear all rolling values while preserving configured parameters."""
        self.__init__(self.period, self.multiplier)


@dataclass(frozen=True)
class SignalState:
    """Store the source's two mutually exclusive signal latches."""

    previous_buy: bool = False
    previous_sell: bool = False

    def update(self, trend: int, close: float, vwap: float) -> tuple[str | None, SignalState]:
        """Return ``(signal, next_state)`` using the source's gated conditions."""
        if not self.previous_buy and trend == 1 and close > vwap:
            return "LONG", SignalState(previous_buy=True, previous_sell=False)
        if not self.previous_sell and trend == -1 and close < vwap:
            return "SHORT", SignalState(previous_buy=False, previous_sell=True)
        return None, self


class VwapSupertrendBuySellConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 453226 configuration with its representable source defaults.

    The legacy fixed ``quantity`` (1 BTC) is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.077

class VwapSupertrendBuySellStrategy(Strategy):
    """Daily VWAP and custom SuperTrend reversal strategy from FMZ 453226.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens the new side only in ``on_position_closed``
    once flat with no pending orders (the source sent one doubled netting order). The
    source has no loss exit, so a ``stop_loss_pct`` stop from the actual average fill
    (``avg_px_open``) is checked on completed bars; it cancels open orders and closes
    reduce-only, latched until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: VwapSupertrendBuySellConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.vwap = SessionVwapState()
        self.supertrend = FmzSupertrendState(config.atr_period, config.multiplier)
        self.signal_state = SignalState()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        source_price = (high + low) / 2.0
        vwap = self.vwap.update(bar.ts_event, source_price, bar.volume.as_double())
        result = self.supertrend.update(high, low, close)
        if not allow_orders:
            return
        self._last_close = close
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        # Risk exit runs before indicator readiness and pending-order checks.
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            high, low, is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
        if vwap is None or result is None or self._has_pending():
            return

        _, trend = result
        signal, self.signal_state = self.signal_state.update(trend, close, vwap)
        if signal is not None:
            self._enter(signal, close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, signal: str, price: float) -> None:
        """Open one managed position; a reversal closes the old side first."""
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (signal == "LONG" and is_long) or (signal == "SHORT" and is_short):
            return
        side = OrderSide.BUY if signal == "LONG" else OrderSide.SELL
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

    def _open(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        return True

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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
    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.vwap.reset()
        self.supertrend.reset()
        self.signal_state = SignalState()
        self._exit_pending = False
        self._deferred_entry = None
        self._last_close = None
