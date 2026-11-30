from __future__ import annotations

from collections import deque
from datetime import timedelta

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "momentum-keltner-channel-breakout"
STOP_LOSS_PCT_MIN = 0.1
STOP_LOSS_PCT_MAX = 99.99


class MomentumKeltnerChannelBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    keltner_period: PositiveInt = 20
    atr_multiplier: PositiveFloat = 1.5
    momentum_period: PositiveInt = 14
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 2.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class _PineEma:
    """Calculate an EMA with Pine's SMA seed and recursive updates."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._seed: deque[float] = deque()
        self._value: float | None = None

    @property
    def initialized(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float:
        if self._value is None:
            raise RuntimeError("EMA is not initialized")
        return self._value

    def update(self, close: float) -> None:
        if self._value is None:
            self._seed.append(close)
            if len(self._seed) == self._period:
                self._value = sum(self._seed) / self._period
                self._seed.clear()
            return
        alpha = 2.0 / (self._period + 1.0)
        self._value = alpha * close + (1.0 - alpha) * self._value

    def reset(self) -> None:
        self._seed.clear()
        self._value = None


class _Momentum:
    """Return the current close minus the close from exactly N bars ago."""

    def __init__(self, period: int) -> None:
        self._closes: deque[float] = deque(maxlen=period + 1)

    @property
    def initialized(self) -> bool:
        return len(self._closes) == self._closes.maxlen

    @property
    def value(self) -> float:
        if not self.initialized:
            raise RuntimeError("Momentum is not initialized")
        return self._closes[-1] - self._closes[0]

    def update(self, close: float) -> None:
        self._closes.append(close)

    def reset(self) -> None:
        self._closes.clear()


def _evaluate_signals(
    previous_close: float | None,
    previous_upper: float | None,
    previous_middle: float | None,
    previous_lower: float | None,
    close: float,
    upper: float,
    middle: float,
    lower: float,
    momentum: float,
) -> tuple[bool, bool, bool, bool]:
    """Return long entry, short entry, long exit, and short exit flags."""

    if (
        previous_close is None
        or previous_upper is None
        or previous_middle is None
        or previous_lower is None
    ):
        return False, False, momentum < 0.0, momentum > 0.0
    crosses_upper = previous_close <= previous_upper and close > upper
    crosses_lower = previous_close >= previous_lower and close < lower
    crosses_middle_down = previous_close >= previous_middle and close < middle
    crosses_middle_up = previous_close <= previous_middle and close > middle
    return (
        crosses_upper and momentum > 0.0,
        crosses_lower and momentum < 0.0,
        crosses_middle_down or momentum < 0.0,
        crosses_middle_up or momentum > 0.0,
    )


class MomentumKeltnerChannelBreakout(Strategy):
    """Trade Keltner breakouts confirmed by close momentum.

    Signals use the completed 15-minute bar. Opposite entries reverse an open
    position, while middle-line crosses and momentum sign changes close only the
    matching side, preserving the source position lifecycle.

    Strategy Refactor V3: openings are sized by the shared capital-fraction decision
    with the Runtime exposure snapshot (legacy notional_fraction 2.0 of balance maps to
    leverage 2 x order_fraction 1.0; no account-balance reads). A reversal closes
    reduce-only first and opens the new side only once ``on_position_closed`` proves
    the account flat with nothing pending (same bar only). Signal exits and the added
    ``stop_loss_pct`` loss exit from the actual average fill cancel open orders and
    latch reduce-only closes until actually flat.
    """

    def __init__(self, config: MomentumKeltnerChannelBreakoutConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction must not exceed max_total_exposure_fraction")
        if not STOP_LOSS_PCT_MIN <= float(config.stop_loss_pct) <= STOP_LOSS_PCT_MAX:
            raise ValueError("stop_loss_pct must be within [0.1, 99.99]")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = _PineEma(int(config.keltner_period))
        self._atr = AverageTrueRange(int(config.keltner_period))
        self._momentum = _Momentum(int(config.momentum_period))
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_middle: float | None = None
        self._previous_lower: float | None = None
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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, emit_signal=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if self._exit_pending and self._latch_exit():
            return
        if self._has_pending():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (is_long or is_short) and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        ):
            self._latch_exit()
            return
        if signals is None:
            return

        long_entry, short_entry, exit_long, exit_short = signals
        close = bar.close.as_double()

        if long_entry and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_entry and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif (is_long and exit_long) or (is_short and exit_short):
            self._latch_exit()

    def _advance(
        self,
        bar: Bar,
        *,
        emit_signal: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ema.update(close)
        self._atr.handle_bar(bar)
        self._momentum.update(close)
        if not (self._ema.initialized and self._atr.initialized and self._momentum.initialized):
            return None

        middle = self._ema.value
        atr_offset = float(self._atr.value) * float(self.config.atr_multiplier)
        upper = middle + atr_offset
        lower = middle - atr_offset
        signals = (
            _evaluate_signals(
                self._previous_close,
                self._previous_upper,
                self._previous_middle,
                self._previous_lower,
                close,
                upper,
                middle,
                lower,
                self._momentum.value,
            )
            if emit_signal
            else None
        )
        self._previous_close = close
        self._previous_upper = upper
        self._previous_middle = middle
        self._previous_lower = lower
        return signals

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry runs on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, checked on completed bars.

        A net position without a strategy position record (e.g. after a restart) has no
        recoverable entry, so it is treated as hit and closed rather than left unprotected.
        """
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; the new side waits until actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or self._has_pending() or self.cache.positions_open(
            instrument_id=self.config.instrument_id,
        ):
            return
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
        self._ema.reset()
        self._atr.reset()
        self._momentum.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_middle = None
        self._previous_lower = None
        self._exit_pending = False
        self._deferred_entry = None
