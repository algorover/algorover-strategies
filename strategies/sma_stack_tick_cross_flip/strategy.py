from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sma-stack-tick-cross-flip"


class SmaStackTickCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_sma_length: PositiveInt = 20
    medium_sma_length: PositiveInt = 50
    slow_sma_length: PositiveInt = 100
    anchor_sma_length: PositiveInt = 200
    use_tick_cross: bool = True
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SmaStackTickCrossFlip(Strategy):
    """Multi-SMA trend filter with tick-precise SMA50 cross entries.

    FMZ index 3874 (多层移动平均线交叉精确时序趋势跟踪策略-Multi-Layer-Moving-Average-Cross-Precise-Timing-Trend-Following-Strategy.md).
    Executable Pine: golden cross via high vs SMA50 with prior low below SMA50; death cross
    symmetric; uptrend requires SMA50>SMA100>SMA200; exits on low crossunder SMA20 /
    high crossover SMA20. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The source exits are SMA20 crosses only, so V3 adds ``stop_loss_pct`` from the actual
    average fill on completed bars; a hit latches (cancel orders, keep closing
    reduce-only) until flat with nothing pending. An entry against an open position
    closes reduce-only first and opens the new side only in ``on_position_closed`` once
    flat with nothing pending; an SMA20 exit bar only closes, as in the source.
    """

    def __init__(self, config: SmaStackTickCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be between 0.1 and 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._sma_fast = SimpleMovingAverage(int(config.fast_sma_length))
        self._sma_medium = SimpleMovingAverage(int(config.medium_sma_length))
        self._sma_slow = SimpleMovingAverage(int(config.slow_sma_length))
        self._sma_anchor = SimpleMovingAverage(int(config.anchor_sma_length))
        self._prev_low: float | None = None
        self._prev_high: float | None = None
        self._prev_sma_fast: float | None = None
        self._prev_sma_medium: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (is_long and signals["exit_long"]) or (is_short and signals["exit_short"])
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not exiting and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        return self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_low = self._prev_low
        prev_high = self._prev_high
        prev_fast = self._prev_sma_fast
        prev_medium = self._prev_sma_medium

        self._sma_fast.update_raw(close)
        self._sma_medium.update_raw(close)
        self._sma_slow.update_raw(close)
        self._sma_anchor.update_raw(close)

        if not all(
            x.initialized
            for x in (
                self._sma_fast,
                self._sma_medium,
                self._sma_slow,
                self._sma_anchor,
            )
        ):
            self._prev_low = low
            self._prev_high = high
            if self._sma_fast.initialized:
                self._prev_sma_fast = float(self._sma_fast.value)
            if self._sma_medium.initialized:
                self._prev_sma_medium = float(self._sma_medium.value)
            return None

        sma_fast = float(self._sma_fast.value)
        sma_medium = float(self._sma_medium.value)
        sma_slow = float(self._sma_slow.value)
        sma_anchor = float(self._sma_anchor.value)

        long_sig = short_sig = exit_long = exit_short = False
        if trade and prev_low is not None and prev_high is not None:
            uptrend = sma_medium > sma_slow and sma_slow > sma_anchor
            downtrend = sma_medium < sma_slow and sma_slow < sma_anchor
            if self.config.use_tick_cross and prev_medium is not None:
                golden = high >= sma_medium and prev_low < prev_medium
                death = low <= sma_medium and prev_high > prev_medium
            else:
                golden = prev_fast is not None and prev_fast <= prev_medium and sma_fast > sma_medium
                death = prev_fast is not None and prev_fast >= prev_medium and sma_fast < sma_medium
            long_sig = golden and uptrend
            short_sig = death and downtrend
            if prev_fast is not None:
                exit_long = prev_low >= prev_fast and low < sma_fast
                exit_short = prev_high <= prev_fast and high > sma_fast

        self._prev_low = low
        self._prev_high = high
        self._prev_sma_fast = sma_fast
        self._prev_sma_medium = sma_medium
        return {
            "long": long_sig,
            "short": short_sig,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """V3 percent loss exit from the actual average fill (restart-safe)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        sl = float(self.config.stop_loss_pct)
        high = bar.high.as_double() * 100.0
        low = bar.low.as_double() * 100.0
        if is_long:
            return low <= entry * (100.0 - sl)
        return high >= entry * (100.0 + sl)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sma_fast.reset()
        self._sma_medium.reset()
        self._sma_slow.reset()
        self._sma_anchor.reset()
        self._prev_low = None
        self._prev_high = None
        self._prev_sma_fast = None
        self._prev_sma_medium = None
        self._exit_pending = False
        self._deferred_entry = None
