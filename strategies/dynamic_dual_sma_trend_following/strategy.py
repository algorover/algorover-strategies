from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import isfinite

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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "dynamic-dual-sma-trend-following"


@dataclass(frozen=True)
class DualSmaSignal:
    """Describe the source signal state for one completed bar."""

    sma_high: float
    sma_low: float
    buy: bool
    sell: bool


class DualSmaSignalState:
    """Calculate high/low SMAs and the source five-bar slope filter."""

    def __init__(self, sma_period: int, slope_threshold: float) -> None:
        if sma_period <= 0:
            raise ValueError("sma_period must be positive")
        if not isfinite(slope_threshold) or slope_threshold <= 0.0:
            raise ValueError("slope_threshold must be finite and positive")
        self.sma_period = sma_period
        self.slope_threshold = slope_threshold
        size = sma_period + 5
        self._highs: deque[float] = deque(maxlen=size)
        self._lows: deque[float] = deque(maxlen=size)
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        """Return whether the current, prior, and five-bar-shifted SMAs exist."""
        return len(self._highs) == self._highs.maxlen

    def update(self, high: float, low: float, close: float) -> DualSmaSignal | None:
        """Consume one completed OHLC bar and return a signal when initialized."""
        if not all(isfinite(value) and value > 0.0 for value in (high, low, close)):
            raise ValueError("bar prices must be finite and positive")
        if high < low:
            raise ValueError("high must be greater than or equal to low")
        self._highs.append(high)
        self._lows.append(low)
        if not self.initialized:
            self._previous_close = close
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        sma_high = self._mean(highs[-self.sma_period :])
        sma_low = self._mean(lows[-self.sma_period :])
        prior_sma_high = self._mean(highs[-self.sma_period - 1 : -1])
        prior_sma_low = self._mean(lows[-self.sma_period - 1 : -1])
        shifted_sma_high = self._mean(highs[: self.sma_period])
        shifted_sma_low = self._mean(lows[: self.sma_period])
        threshold_fraction = self.slope_threshold * 0.01
        high_significant = abs(sma_high - shifted_sma_high) / shifted_sma_high > threshold_fraction
        low_significant = abs(sma_low - shifted_sma_low) / shifted_sma_low > threshold_fraction
        previous_close = self._previous_close
        assert previous_close is not None
        buy = (
            close > sma_high
            and low < sma_high
            and previous_close < sma_high
            and sma_high > prior_sma_high
            and high_significant
        )
        sell = (
            close < sma_low
            and high > sma_low
            and previous_close > sma_low
            and sma_low < prior_sma_low
            and low_significant
        )
        self._previous_close = close
        return DualSmaSignal(sma_high=sma_high, sma_low=sma_low, buy=buy, sell=sell)

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values)

    def reset(self) -> None:
        """Clear all completed-bar signal history."""
        self._highs.clear()
        self._lows.clear()
        self._previous_close = None


class ProtectionState:
    """Track the source take-profit and close-derived stop for one position."""

    def __init__(self, initial_tp_percent: float, trailing_sl_percent: float) -> None:
        for name, value in (
            ("initial_tp_percent", initial_tp_percent),
            ("trailing_sl_percent", trailing_sl_percent),
        ):
            if not isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        self.tp_fraction = initial_tp_percent * 0.01
        self.stop_fraction = trailing_sl_percent * 0.01
        self.side: str | None = None
        self.take_profit: float | None = None
        self.stop: float | None = None

    def refresh(self, side: str, entry_price: float, signal_close: float) -> None:
        """Replace protection levels when Pine reissues strategy.exit."""
        if side not in {"long", "short"}:
            raise ValueError("side must be long or short")
        if not all(isfinite(value) and value > 0.0 for value in (entry_price, signal_close)):
            raise ValueError("entry_price and signal_close must be finite and positive")
        self.side = side
        if side == "long":
            self.take_profit = entry_price * (1.0 + self.tp_fraction)
            self.stop = signal_close * (1.0 - self.stop_fraction)
        else:
            self.take_profit = entry_price * (1.0 - self.tp_fraction)
            self.stop = signal_close * (1.0 + self.stop_fraction)

    def triggered(self, high: float, low: float) -> bool:
        """Return whether the completed bar crossed either active protection level."""
        if self.side is None or self.take_profit is None or self.stop is None:
            return False
        if self.side == "long":
            return high >= self.take_profit or low <= self.stop
        return low <= self.take_profit or high >= self.stop

    def reset(self) -> None:
        """Clear protection after the corresponding position closes."""
        self.side = None
        self.take_profit = None
        self.stop = None


class DynamicDualSmaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ dual-SMA trend-following migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    sma_period: PositiveInt = 20
    initial_tp_percent: PositiveFloat = 5.0
    trailing_sl_percent: PositiveFloat = 1.0
    slope_threshold: PositiveFloat = 0.05
    warmup_days: PositiveInt = 25
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class DynamicDualSmaTrendFollowing(Strategy):
    """Trade both directions from dual-SMA breakouts with source protection.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side only once the
    strategy is flat with no working orders. The source take-profit and
    close-derived stop are kept; when either triggers, open orders are
    cancelled and reduce-only closes latch until actually flat. After a restart
    protection is rebuilt from the cached ``avg_px_open``; a net position without
    a strategy position record is latch-closed instead.
    """

    def __init__(self, config: DynamicDualSmaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self._pending_reversal: tuple[str, float] | None = None
        self._exit_pending = False
        required = config.bar_type.spec.timedelta * (config.sma_period + 5)
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal_state = DualSmaSignalState(config.sma_period, config.slope_threshold)
        self.protection = ProtectionState(config.initial_tp_percent, config.trailing_sl_percent)
        self._pending_entry_close: float | None = None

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
            self.signal_state.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        side = self._position_side()
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or (side is not None and not self._has_entry_record()):
            # Restart without a usable strategy position record: fail-safe latch close.
            self.signal_state.update(high, low, close)
            self._run_exit_latch(side)
            return
        self._sync_protection(side, close)

        if side is not None and self.protection.triggered(high, low):
            self.protection.reset()
            self.signal_state.update(high, low, close)
            self._run_exit_latch(side)
            return

        signal = self.signal_state.update(high, low, close)
        if signal is None:
            return
        if side == "long" and signal.sell:
            self.protection.reset()
            self._reverse("short", close)
        elif side == "short" and signal.buy:
            self.protection.reset()
            self._reverse("long", close)
        elif side is None and signal.buy:
            self._enter("long", close)
        elif side is None and signal.sell:
            self._enter("short", close)
        elif side == "long" and signal.buy:
            self.protection.refresh("long", self._position_entry_price(), close)
        elif side == "short" and signal.sell:
            self.protection.refresh("short", self._position_entry_price(), close)

    def _position_side(self) -> str | None:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return "long"
        if self.portfolio.is_net_short(self.config.instrument_id):
            return "short"
        return None

    def _sync_protection(self, side: str | None, close: float) -> None:
        if side is None:
            self.protection.reset()
            return
        if self.protection.side == side:
            return
        signal_close = self._pending_entry_close if self._pending_entry_close is not None else close
        self.protection.refresh(side, self._position_entry_price(), signal_close)
        self._pending_entry_close = None

    def _position_entry_price(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            raise RuntimeError("Open position unavailable")
        return float(positions[0].avg_px_open)

    def _has_entry_record(self) -> bool:
        """True when a strategy position record with a usable ``avg_px_open`` exists."""
        positions = self._open_positions()
        if not positions:
            return False
        avg_px = float(positions[0].avg_px_open or 0.0)
        return isfinite(avg_px) and avg_px > 0.0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, side: str | None) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if side is not None or self._open_positions():
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _reverse(self, side: str, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending_orders():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: str, price: float) -> None:
        if self._has_pending_orders():
            return
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "long" else OrderSide.SELL,
            quantity=quantity,
        )
        self._pending_entry_close = price
        self.submit_order(order)

    def _position_quantity(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self.signal_state.reset()
        self.protection.reset()

    def on_reset(self) -> None:
        self.signal_state.reset()
        self.protection.reset()
        self._pending_entry_close = None
        self._pending_reversal = None
        self._exit_pending = False
