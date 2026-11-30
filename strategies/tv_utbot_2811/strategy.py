from __future__ import annotations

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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "tv-utbot-2811"


@dataclass(frozen=True)
class UtbotSignal:
    """Return the completed-bar trailing-stop state and reversal signals."""

    atr: float
    trailing_stop: float
    buy: bool
    sell: bool


class UtbotState:
    """Calculate Pine v2 ATR and the recursive UT Bot trailing stop."""

    def __init__(self, key_value: float, atr_period: int) -> None:
        if not isfinite(key_value) or key_value <= 0.0:
            raise ValueError("key_value must be finite and positive")
        if atr_period <= 0:
            raise ValueError("atr_period must be positive")
        self.key_value = key_value
        self.atr_period = atr_period
        self._previous_close: float | None = None
        self._atr: float | None = None
        self._seed_true_range_sum = 0.0
        self._true_range_count = 0
        self._trailing_stop: float | None = None

    @property
    def initialized(self) -> bool:
        """Return whether the Wilder ATR seed and trailing stop exist."""
        return self._atr is not None and self._trailing_stop is not None

    def update(self, high: float, low: float, close: float) -> UtbotSignal | None:
        """Consume one completed bar and return a signal after ATR warm-up."""
        if not all(isfinite(value) for value in (high, low, close)):
            raise ValueError("bar prices must be finite")
        if low <= 0.0 or high < low or close < low or close > high:
            raise ValueError("bar prices must form a positive valid range")

        previous_close = self._previous_close
        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))

        if self._atr is None:
            self._seed_true_range_sum += true_range
            self._true_range_count += 1
            if self._true_range_count == self.atr_period:
                self._atr = self._seed_true_range_sum / self.atr_period
        else:
            self._atr = (
                self._atr * (self.atr_period - 1) + true_range
            ) / self.atr_period

        if self._atr is None:
            self._previous_close = close
            return None

        prior_stop = self._trailing_stop
        comparison_stop = prior_stop if prior_stop is not None else 0.0
        loss = self.key_value * self._atr
        if close > comparison_stop and previous_close is not None and previous_close > comparison_stop:
            trailing_stop = max(comparison_stop, close - loss)
        elif close < comparison_stop and previous_close is not None and previous_close < comparison_stop:
            trailing_stop = min(comparison_stop, close + loss)
        elif close > comparison_stop:
            trailing_stop = close - loss
        else:
            trailing_stop = close + loss

        # Pine crossover requires both current and previous stop values.
        buy = (
            prior_stop is not None
            and previous_close is not None
            and close > trailing_stop
            and previous_close <= prior_stop
        )
        sell = (
            prior_stop is not None
            and previous_close is not None
            and close < trailing_stop
            and previous_close >= prior_stop
        )
        self._trailing_stop = trailing_stop
        self._previous_close = close
        return UtbotSignal(
            atr=self._atr,
            trailing_stop=trailing_stop,
            buy=buy,
            sell=sell,
        )

    def reset(self) -> None:
        """Clear ATR and recursive trailing-stop state."""
        self._previous_close = None
        self._atr = None
        self._seed_true_range_sum = 0.0
        self._true_range_count = 0
        self._trailing_stop = None


class TvUtbotStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the source UT Bot strategy migration."""

    instrument_id: InstrumentId
    bar_type: BarType
    key_value: PositiveFloat = 10.0
    atr_period: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class TvUtbotStrategy(Strategy):
    """Reverse between long and short when price crosses the ATR stop.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A flip closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so a ``stop_loss_pct`` stop from
    the actual average fill (``avg_px_open``) is checked on completed bars; it cancels
    open orders and closes reduce-only, latched until flat with nothing pending.

    The legacy fixed ``trade_size`` of 1 ETH maps to leverage 1 x order_fraction 0.0186
    of the 100000 initial capital (1 x the 1860.175 median daily ETHUSDT close over
    2026-05-22..2026-08-20).

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    percent loss exit from avg_px_open and exit latch.
    """

    def __init__(self, config: TvUtbotStrategyConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required = config.bar_type.spec.timedelta * config.atr_period
        available = timedelta(days=config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal_state = UtbotState(float(config.key_value), int(config.atr_period))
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
            self.signal_state.update(
                data.high.as_double(),
                data.low.as_double(),
                data.close.as_double(),
            )

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        buy_sig, sell_sig = self._advance(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and not self._exit_pending and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending() or (not buy_sig and not sell_sig):
            return
        close = bar.close.as_double()
        if buy_sig and not is_long:
            entry = (OrderSide.BUY, close)
        elif sell_sig and not is_short:
            entry = (OrderSide.SELL, close)
        else:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = entry
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._open(*entry)

    def _advance(self, bar: Bar) -> tuple[bool, bool]:
        signal = self.signal_state.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if signal is None:
            return False, False
        return signal.buy, signal.sell

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(*entry)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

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
        self.signal_state.reset()

    def on_reset(self) -> None:
        self.signal_state.reset()
        self._exit_pending = False
        self._deferred_entry = None
