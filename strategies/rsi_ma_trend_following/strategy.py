from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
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

STRATEGY_SLUG = "rsi-ma-trend-following"


def evaluate_signal(
    rsi: float,
    ma_roc_pct: float,
    long_rsi_threshold: float,
    short_rsi_threshold: float,
    long_roc_threshold: float,
    short_roc_threshold: float,
) -> tuple[bool, bool]:
    """Return the source long and short conditions in that order."""
    return (
        rsi >= long_rsi_threshold and ma_roc_pct <= long_roc_threshold,
        rsi <= short_rsi_threshold and ma_roc_pct >= short_roc_threshold,
    )


def retro_weighted_moving_average(values: list[float], period: int) -> float | None:
    """Return the Pine RWMA, where observations older than four bars weigh 1.3x."""
    if period < 1:
        raise ValueError("period must be positive")
    if len(values) < period:
        return None
    window = values[-period:]
    weighted_sum = 0.0
    denominator = 0.0
    for age, value in enumerate(reversed(window)):
        weight = 1.0 if age <= 3 else 1.3
        weighted_sum += value * weight
        denominator += weight
    return weighted_sum / denominator


class RsiMaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the FMZ RSI and moving-average trend strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    rsi_period: PositiveInt = 20
    ma_period: PositiveInt = 20
    ma_type: str = "RWMA"
    rsi_long_threshold: PositiveFloat = 60.0
    rsi_short_threshold: PositiveFloat = 40.0
    roc_ma_long_threshold: float = -1.0
    roc_ma_short_threshold: PositiveFloat = 1.0
    take_profit_activation_atr: PositiveFloat = 4.0
    trailing_stop_pct: PositiveFloat = 3.0
    stop_loss_atr: PositiveFloat = 3.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 50000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RsiMaTrendFollowing(Strategy):
    """Port of the FMZ RSI plus RWMA/SMA trend-following Pine strategy.

    The strategy preserves the unusual source direction: high RSI combined
    with negative moving-average ROC enters long, while low RSI combined with
    positive moving-average ROC enters short. Its trailing state follows the
    source bar-by-bar ordering after activation.

    Changelog:
    - 2026-09-26: Strategy Refactor V3. The account-balance fixed-ratio money
      management (``initial_cash_fraction`` of the balance, adjusted by
      ``increasing_order_amount`` per ``fixed_ratio`` of balance change) is replaced by
      the shared capital-fraction decision against the Runtime exposure snapshot
      (``order_fraction`` 0.95 of initial capital at leverage 1). A reversal closes
      reduce-only first and opens the new side only in ``on_position_closed`` once flat
      with no pending orders. The ATR stop and trailing exits cancel open orders and
      close reduce-only through a persistent latch; a position without recorded stop
      state (restart) is closed through the latch.
    """

    def __init__(self, config: RsiMaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.ma_type not in {"RWMA", "SMA"}:
            raise ValueError("ma_type must be RWMA or SMA")
        if config.rsi_short_threshold >= config.rsi_long_threshold:
            raise ValueError("rsi_short_threshold must be below rsi_long_threshold")
        if config.roc_ma_long_threshold > 0.0:
            raise ValueError("roc_ma_long_threshold must be non-positive")
        if float(config.stop_loss_atr) < 0.1:
            raise ValueError("stop_loss_atr must be at least 0.1")
        if not 0.1 <= float(config.trailing_stop_pct) < 100.0:
            raise ValueError("trailing_stop_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.rsi = RelativeStrengthIndex(config.rsi_period, ma_type=MovingAverageType.WILDER)
        self._closes: deque[float] = deque(maxlen=config.ma_period)
        self._ma_values: deque[float] = deque(maxlen=config.ma_period + 1)
        self._previous_close: float | None = None
        self._atr_seed: list[float] = []
        self._atr: float | None = None

        self._side = 0
        self._stop_loss: float | None = None
        self._trailing_activation: float | None = None
        self._trailing_offset: float | None = None
        self._trailing_stop: float | None = None
        self._trailing_active = False
        self._exit_pending = False
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self._stopping = False

    def on_start(self) -> None:
        self._stopping = False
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
        rsi, ma_roc = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._pending_entry_side = None
        iid = self.config.instrument_id
        in_position = self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)
        if self._exit_pending:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position and self._side == 0:
            # Restart without recorded ATR stop state: exit, never hold unprotected.
            self._latch_exit(True)
            return
        if self._has_pending():
            return
        if not in_position and self._side != 0:
            # The recorded entry never became a position (e.g. rejected); drop its stop state.
            self._clear_risk_state()
        if self._manage_exit(bar):
            return
        if rsi is None or ma_roc is None or self._atr is None:
            return

        long_signal, short_signal = evaluate_signal(
            rsi,
            ma_roc,
            float(self.config.rsi_long_threshold),
            float(self.config.rsi_short_threshold),
            float(self.config.roc_ma_long_threshold),
            float(self.config.roc_ma_short_threshold),
        )
        close = bar.close.as_double()
        if long_signal and self._side != 1:
            opposite = self._side == -1
            if opposite:
                self._clear_risk_state()
            self._set_position(OrderSide.BUY, close, opposite_open=opposite)
        elif short_signal and self._side != -1:
            opposite = self._side == 1
            if opposite:
                self._clear_risk_state()
            self._set_position(OrderSide.SELL, close, opposite_open=opposite)

    def _advance(self, bar: Bar) -> tuple[float | None, float | None]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self.rsi.update_raw(close)
        self._update_atr(high, low, close)
        self._closes.append(close)

        moving_average = self._moving_average()
        if moving_average is not None:
            self._ma_values.append(moving_average)
        ma_roc = None
        if len(self._ma_values) > self.config.ma_period:
            prior = self._ma_values[0]
            ma_roc = 100.0 * (moving_average / prior - 1.0) if prior != 0.0 else 0.0
        rsi = self.rsi.value if self.rsi.initialized else None
        return rsi, ma_roc

    def _moving_average(self) -> float | None:
        values = list(self._closes)
        if len(values) < self.config.ma_period:
            return None
        if self.config.ma_type == "SMA":
            return sum(values) / len(values)
        return retro_weighted_moving_average(values, self.config.ma_period)

    def _update_atr(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        self._previous_close = close
        period = 20
        if self._atr is None:
            self._atr_seed.append(true_range)
            if len(self._atr_seed) == period:
                self._atr = sum(self._atr_seed) / period
            return
        self._atr = (self._atr * (period - 1) + true_range) / period

    def _manage_exit(self, bar: Bar) -> bool:
        if self._side == 0:
            return False
        high = bar.high.as_double()
        low = bar.low.as_double()

        if not self._trailing_active:
            assert self._stop_loss is not None
            assert self._trailing_activation is not None
            activation_hit = (
                high >= self._trailing_activation
                if self._side == 1
                else low <= self._trailing_activation
            )
            stop_hit = low <= self._stop_loss if self._side == 1 else high >= self._stop_loss
            if activation_hit:
                self._trailing_active = True
                self._stop_loss = None
                self._trailing_activation = None
            elif stop_hit:
                self._exit_position()
                return True

        if not self._trailing_active:
            return False
        assert self._trailing_offset is not None
        theoretical = (
            high - self._trailing_offset
            if self._side == 1
            else low + self._trailing_offset
        )
        if self._trailing_stop is None:
            self._trailing_stop = theoretical
        elif self._side == 1 and theoretical > self._trailing_stop:
            self._trailing_stop = theoretical
        elif self._side == -1 and theoretical < self._trailing_stop:
            self._trailing_stop = theoretical
        elif self._side == 1 and low <= self._trailing_stop:
            self._exit_position()
            return True
        elif self._side == -1 and high >= self._trailing_stop:
            self._exit_position()
            return True
        return False

    def _enter(self, side: OrderSide, close: float) -> None:
        atr = self._atr
        if atr is None:
            return
        quantity = self._qty(close)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            )
        )
        self._side = 1 if side == OrderSide.BUY else -1
        direction = float(self._side)
        self._stop_loss = close - direction * float(self.config.stop_loss_atr) * atr
        self._trailing_activation = (
            close + direction * float(self.config.take_profit_activation_atr) * atr
        )
        self._trailing_offset = (
            self._trailing_activation * float(self.config.trailing_stop_pct) / 100.0
        )
        self._trailing_stop = None
        self._trailing_active = False

    def _exit_position(self) -> None:
        self._clear_risk_state()
        self._latch_exit(True)

    def _clear_risk_state(self) -> None:
        self._side = 0
        self._stop_loss = None
        self._trailing_activation = None
        self._trailing_offset = None
        self._trailing_stop = None
        self._trailing_active = False

    def _set_position(self, side: OrderSide, price: float, *, opposite_open: bool) -> None:
        """Close any opposite position first; open only once flat (see on_position_closed)."""
        if opposite_open:
            self._pending_entry_side = side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        """Submit a deferred flip only after the prior position is flat."""
        if self._stopping or self._pending_entry_side is None:
            return
        if event.instrument_id != self.config.instrument_id:
            return
        side = self._pending_entry_side
        self._pending_entry_side = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, self._pending_entry_price)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry happens on this path.
        """
        self._exit_pending = True
        self._pending_entry_side = None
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
        self._stopping = True
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self._closes.clear()
        self._ma_values.clear()
        self._previous_close = None
        self._atr_seed.clear()
        self._atr = None
        self._clear_risk_state()
        self._exit_pending = False
        self._pending_entry_side = None
        self._pending_entry_price = 0.0
        self._stopping = False
