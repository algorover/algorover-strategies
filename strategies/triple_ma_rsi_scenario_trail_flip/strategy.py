from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageFactory, MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-ma-rsi-scenario-trail-flip"


class TripleMaRsiScenarioTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_fast_length: PositiveInt = 20
    ma_mid_length: PositiveInt = 50
    ma_slow_length: PositiveInt = 200
    rsi_length: PositiveInt = 14
    rsi_long_cap: PositiveFloat = 70.0
    rsi_short_floor: PositiveFloat = 30.0
    take_profit_pct: PositiveFloat = 0.005
    trail_offset_pct: PositiveFloat = 0.0005
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TripleMaRsiScenarioTrailFlip(Strategy):
    """Triple-SMA scenario long/short flip with RSI filter and percent trail bracket.

    FMZ index 3864 (Multi-MA-Trend-Following-with-RSI-Momentum-Strategy.md). Long when
    any of scenarios 1/2/5 (bullish MA stacks) and RSI<70; short on scenarios 3/4/6
    with RSI>30. Entry ``strategy.exit`` uses Pine absolute ``limit=close+250`` and
    ``trail_offset=25`` converted to ``take_profit_pct`` / ``trail_offset_pct`` (~50k
    reference). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal or a same-bar re-entry after the take-profit closes reduce-only first and
    opens only in ``on_position_closed`` once flat with no pending orders. The trailing
    stop leg cancels open orders and latches reduce-only closes until flat; after a
    restart the bracket is rebuilt from the actual average fill.
    """

    def __init__(self, config: TripleMaRsiScenarioTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.0 < config.trail_offset_pct < 1.0:
            raise ValueError("trail_offset_pct must be in (0, 1)")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct must be in (0, 1)")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma_fast = MovingAverageFactory.create(
            int(config.ma_fast_length),
            MovingAverageType.SIMPLE,
        )
        self._ma_mid = MovingAverageFactory.create(
            int(config.ma_mid_length),
            MovingAverageType.SIMPLE,
        )
        self._ma_slow = MovingAverageFactory.create(
            int(config.ma_slow_length),
            MovingAverageType.SIMPLE,
        )
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._trail_peak: float | None = None
        self._trail_floor: float | None = None
        self._take_profit: float | None = None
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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar=bar, trade=True)
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if in_position and not self._exit_pending and self._bracket_missing(is_long):
            # Restart without bracket state: rebuild it from the actual average fill.
            entry = self._entry_price()
            if entry is None:
                self._clear_bracket()
                self._latch_exit(True)
                return
            self._set_bracket(OrderSide.BUY if is_long else OrderSide.SELL, entry)
        if self._exit_pending or (in_position and self._trail_stop_hit(close, is_long=is_long)):
            self._clear_bracket()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = in_position and self._take_profit_hit(close, is_long=is_long)
        side = None
        if signals["long"] and (not is_long or exiting):
            side = OrderSide.BUY
        elif signals["short"] and (not is_short or exiting):
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new position opens only once actually flat.
            self._clear_bracket()
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, bool] | None:
        close = bar.close.as_double()
        self._ma_fast.update_raw(close)
        self._ma_mid.update_raw(close)
        self._ma_slow.update_raw(close)
        self._rsi.update_raw(close)
        if not (
            self._ma_fast.initialized
            and self._ma_mid.initialized
            and self._ma_slow.initialized
            and self._rsi.initialized
        ):
            return None

        tr20 = float(self._ma_fast.value)
        tr50 = float(self._ma_mid.value)
        tr200 = float(self._ma_slow.value)
        rsi = float(self._rsi.value)

        scenario1 = tr20 > tr50 and tr50 > tr200
        scenario2 = tr50 > tr20 and tr20 > tr200
        scenario5 = tr20 > tr200 and tr200 > tr50
        scenario3 = tr200 > tr50 and tr50 > tr20
        scenario4 = tr50 > tr200 and tr200 > tr20
        scenario6 = tr200 > tr20 and tr20 > tr50

        long_sig = (scenario1 or scenario2 or scenario5) and rsi < float(self.config.rsi_long_cap)
        short_sig = (scenario3 or scenario4 or scenario6) and rsi > float(self.config.rsi_short_floor)
        return {"long": long_sig, "short": short_sig}

    def _bracket_missing(self, is_long: bool) -> bool:
        if self._take_profit is None:
            return True
        return (self._trail_peak if is_long else self._trail_floor) is None

    def _trail_stop_hit(self, close: float, *, is_long: bool) -> bool:
        """Source trailing stop leg (percent offset from the best close since entry)."""
        offset = float(self.config.trail_offset_pct)
        if is_long:
            if self._trail_peak is None:
                return False
            self._trail_peak = max(self._trail_peak, close)
            return close <= self._trail_peak * (1.0 - offset)
        if self._trail_floor is None:
            return False
        self._trail_floor = min(self._trail_floor, close)
        return close >= self._trail_floor * (1.0 + offset)

    def _take_profit_hit(self, close: float, *, is_long: bool) -> bool:
        if self._take_profit is None:
            return False
        return close >= self._take_profit if is_long else close <= self._take_profit

    def _set_bracket(self, side: OrderSide, price: float) -> None:
        tp_pct = float(self.config.take_profit_pct)
        if side == OrderSide.BUY:
            self._trail_peak = price
            self._take_profit = price * (1.0 + tp_pct)
            self._trail_floor = None
        else:
            self._trail_floor = price
            self._take_profit = price * (1.0 - tp_pct)
            self._trail_peak = None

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
        self._set_bracket(side, price)

    def _clear_bracket(self) -> None:
        self._trail_peak = None
        self._trail_floor = None
        self._take_profit = None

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
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ma_fast.reset()
        self._ma_mid.reset()
        self._ma_slow.reset()
        self._rsi.reset()
        self._clear_bracket()
        self._exit_pending = False
        self._deferred_entry = None
