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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "smeared-vci-cross-bracket-flip"


class _Sma:
    def __init__(self, period: int) -> None:
        self.period = period
        self._values: deque[float] = deque(maxlen=period)
        self.value: float | None = None
        self.initialized = False

    def update(self, value: float) -> float | None:
        self._values.append(value)
        if len(self._values) < self.period:
            return None
        self.value = sum(self._values) / self.period
        self.initialized = True
        return self.value

    def reset(self) -> None:
        self._values.clear()
        self.value = None
        self.initialized = False


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


class SmearedVciCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 5
    slow_ema_period: PositiveInt = 13
    atr_period: PositiveInt = 96
    smear_period: PositiveInt = 34
    trigger_period: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 0.0043
    take_profit_trail_activation_pct: PositiveFloat = 0.00214
    take_profit_trail_offset_pct: PositiveFloat = 0.0000143
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmearedVciCrossBracketFlip(Strategy):
    """Smeared VCI trigger crossover long/short flip with bracket exits.

    FMZ index 5415 (Trend-Following-Energy-Indicator-Trading-Strategy.md). Pine:
    ``vci=(ema5-ema13)/atr(96)``, ``svci=sma(vci,34)``, ``t=sma(svci,13)``;
    long on ``crossover(svci,t)``, short on ``crossover(t,svci)``; ``strategy.exit``
    bracket plus reverse-signal close. Pine ``fixedSL=300`` / ``fixedTP=150`` /
    ``trailTP=1`` point offsets → ``0.43%`` / ``0.214%`` / ``0.00143%`` (~70k BTC).
    Review 2026-08-21: fix B-class scale (trail offset was ~7× oversized).
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Date window filter omitted.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). The
    fractional stop and trailing take-profit activation are measured from the actual
    average entry (restart-safe); a stop hit latches (cancel orders, keep closing
    reduce-only until flat with nothing pending, no entry on that path) and a position
    without a strategy record is closed the same way. A reversal closes reduce-only first
    and opens the new side only in ``on_position_closed`` once flat with nothing pending.
    """

    def __init__(self, config: SmearedVciCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0001 <= config.stop_loss_pct <= 0.5:
            raise ValueError("stop_loss_pct must be between 0.0001 and 0.5")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_ema_period))
        self._slow = ExponentialMovingAverage(int(config.slow_ema_period))
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._smear = _Sma(int(config.smear_period))
        self._trigger = _Sma(int(config.trigger_period))
        self._prev_svci: float | None = None
        self._prev_trigger: float | None = None
        self._trail_peak: float | None = None
        self._trail_trough: float | None = None
        self._bar_marks: tuple[float, float] = (0.0, 0.0)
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._bar_marks = (high, low)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        if is_long:
            self._trail_peak = close if self._trail_peak is None else max(self._trail_peak, high)
        elif is_short:
            self._trail_trough = close if self._trail_trough is None else min(self._trail_trough, low)
        stop_hit = in_position and self._stop_hit(high, low, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return

        closing = False
        if in_position and self._trail_hit(high, low, is_long=is_long):
            self.close_all_positions(trade_id, reduce_only=True)
            closing = True
            is_long = is_short = False

        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if closing or is_long or is_short:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            if not closing:
                self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, close)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Fractional stop from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        if is_long:
            return low <= entry * (1.0 - sl)
        return high >= entry * (1.0 + sl)

    def _trail_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Trailing take-profit armed once price moves the activation distance from the actual entry."""
        entry = self._entry_price()
        if entry is None:
            return False
        if is_long:
            activation = entry * (1.0 + float(self.config.take_profit_trail_activation_pct))
            if self._trail_peak is not None and self._trail_peak >= activation:
                return low <= self._trail_peak * (1.0 - float(self.config.take_profit_trail_offset_pct))
            return False
        activation = entry * (1.0 - float(self.config.take_profit_trail_activation_pct))
        if self._trail_trough is not None and self._trail_trough <= activation:
            return high >= self._trail_trough * (1.0 + float(self.config.take_profit_trail_offset_pct))
        return False

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._clear_bracket()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _clear_bracket(self) -> None:
        self._trail_peak = None
        self._trail_trough = None

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_svci = self._prev_svci
        prev_trigger = self._prev_trigger

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update_raw(high, low, close)
        if not (self._fast.initialized and self._slow.initialized and self._atr.initialized):
            return None

        atr_val = float(self._atr.value)
        if atr_val == 0.0:
            return None
        vci = (float(self._fast.value) - float(self._slow.value)) / atr_val
        svci_val = self._smear.update(vci)
        if svci_val is None:
            return None
        trigger_val = self._trigger.update(svci_val)
        if trigger_val is None:
            self._prev_svci = svci_val
            self._prev_trigger = trigger_val
            return None

        long_sig = False
        short_sig = False
        if prev_svci is not None and prev_trigger is not None:
            long_sig = _crossed_over(prev_svci, prev_trigger, svci_val, trigger_val)
            short_sig = _crossed_over(prev_trigger, prev_svci, trigger_val, svci_val)

        self._prev_svci = svci_val
        self._prev_trigger = trigger_val
        if not trade:
            return None
        return {"long": long_sig, "short": short_sig}

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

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
        # Seed the trailing extreme from the signal bar, as the source did at entry.
        high, low = self._bar_marks
        self._trail_peak = high if side == OrderSide.BUY else None
        self._trail_trough = low if side == OrderSide.SELL else None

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
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._smear.reset()
        self._trigger.reset()
        self._prev_svci = None
        self._prev_trigger = None
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
