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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-supertrend-pyramid-long"
MAX_LAYERS = 3  # source pyramiding limit


class _PineSupertrend:
    """Pine v5 ``ta.supertrend(factor, atrPeriod)`` with direction."""

    def __init__(self, atr_period: int, factor: float) -> None:
        self.atr_period = atr_period
        self.factor = factor
        self.true_ranges: deque[float] = deque(maxlen=atr_period)
        self.atr: float | None = None
        self.previous_close: float | None = None
        self.upper_band: float | None = None
        self.lower_band: float | None = None
        self.supertrend: float | None = None
        self.direction: int | None = None

    def update(self, high: float, low: float, close: float) -> tuple[float | None, int | None]:
        true_range = high - low
        if self.previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self.previous_close),
                abs(low - self.previous_close),
            )
        prior_close = self.previous_close
        self.previous_close = close
        prior_atr = self.atr
        if self.atr is None:
            self.true_ranges.append(true_range)
            if len(self.true_ranges) < self.atr_period:
                return None, None
            self.atr = sum(self.true_ranges) / self.atr_period
        else:
            self.atr = (self.atr * (self.atr_period - 1) + true_range) / self.atr_period

        middle = (high + low) / 2.0
        upper_band = middle + self.factor * self.atr
        lower_band = middle - self.factor * self.atr
        prior_upper = self.upper_band
        prior_lower = self.lower_band
        prior_supertrend = self.supertrend

        if prior_close is not None and prior_upper is not None and prior_lower is not None:
            if not (lower_band > prior_lower or prior_close < prior_lower):
                lower_band = prior_lower
            if not (upper_band < prior_upper or prior_close > prior_upper):
                upper_band = prior_upper

        if prior_atr is None or prior_upper is None or prior_lower is None:
            direction = 1
        elif prior_supertrend == prior_upper:
            direction = -1 if close > upper_band else 1
        else:
            direction = 1 if close < lower_band else -1

        self.upper_band = upper_band
        self.lower_band = lower_band
        self.direction = direction
        self.supertrend = lower_band if direction == -1 else upper_band
        return self.supertrend, direction

    def reset(self) -> None:
        self.__init__(self.atr_period, self.factor)


class TripleSupertrendPyramidLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_length_1: PositiveInt = 10
    atr_mult_1: PositiveFloat = 1.0
    atr_length_2: PositiveInt = 11
    atr_mult_2: PositiveFloat = 2.0
    atr_length_3: PositiveInt = 12
    atr_mult_3: PositiveFloat = 3.0
    use_entry_sl: bool = True
    use_all_downtrend_exit: bool = True
    use_avg_price_in_loss: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3333
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class TripleSupertrendPyramidLong(Strategy):
    """Three SuperTrend pyramid long with breakeven and trend exits.

    FMZ index 3806 (Multi-Period-Supertrend-Dynamic-Pyramiding-Trading-Strategy.md).
    Long-only pyramiding up to three layers; stop entries on fast SuperTrend and
    highestGreen breakout are approximated with bar high triggers. Source
    ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Changelog 2026-08-17 review: entry-SL arming only when
    ``dir1>0 and dir2<0 and dir3<0``, matching Pine.

    Managed runtime (Strategy Refactor V3): each of the at most three source layers is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy ``layer_fraction`` 0.3333 of
    the account balance) against the Runtime exposure snapshot, so filled layers and reserved
    orders count against the cap of the next layer (at most one layer per bar). The
    breakeven, all-downtrend and average-price-in-loss exits cancel orders and close
    reduce-only through a persistent latch until flat with nothing pending. After a restart
    the layer count is unknown, so no layers are added to the open position; a long without
    an average price is latch-closed.
    """

    def __init__(self, config: TripleSupertrendPyramidLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction * MAX_LAYERS > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 3 layers exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._st1 = _PineSupertrend(int(config.atr_length_1), float(config.atr_mult_1))
        self._st2 = _PineSupertrend(int(config.atr_length_2), float(config.atr_mult_2))
        self._st3 = _PineSupertrend(int(config.atr_length_3), float(config.atr_mult_3))
        self._highest_green = 0.0
        self._entry_prices: list[float] = []
        self._entry_sl_armed: list[bool] = [False, False, False]
        self._long2_fired = False
        self._long3_fired = False
        self._exit_pending = False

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
        state = self._advance(bar, trade=True)
        if self._exit_pending and self._latch_exit():
            return
        if self.portfolio.is_net_long(self.config.instrument_id) and self._average_entry() is None:
            self._latch_exit()  # untracked long: fail closed
            return
        if state is None or self._has_pending():
            return
        self._maybe_exit(bar, state)
        if self._has_pending():
            return
        self._maybe_enter(bar, state)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        open_ = bar.open.as_double()
        st1, dir1 = self._st1.update(high, low, close)
        st2, dir2 = self._st2.update(high, low, close)
        st3, dir3 = self._st3.update(high, low, close)
        if None in (st1, dir1, st2, dir2, st3, dir3):
            return None

        if dir1 is not None and dir1 < 0 and self._highest_green == 0.0:
            self._highest_green = high
        elif self._highest_green > 0.0:
            if high > self._highest_green:
                self._highest_green = high
        if dir1 is not None and dir1 >= 0:
            self._highest_green = 0.0
            self._long2_fired = False
            self._long3_fired = False

        if not trade:
            return None
        return {
            "high": high,
            "low": low,
            "close": close,
            "open": open_,
            "st1": st1,
            "dir1": dir1,
            "dir2": dir2,
            "dir3": dir3,
        }

    def _maybe_exit(self, bar: Bar, state: dict) -> None:
        if not self.portfolio.is_net_long(self.config.instrument_id):
            self._entry_prices.clear()
            self._entry_sl_armed = [False, False, False]
            return

        close = state["close"]
        open_ = state["open"]
        low = state["low"]

        if (
            self.config.use_entry_sl
            and state["dir1"] > 0
            and state["dir2"] < 0
            and state["dir3"] < 0
        ):
            for idx, entry_price in enumerate(list(self._entry_prices)):
                if idx >= 3:
                    break
                if low > entry_price:
                    self._entry_sl_armed[idx] = True
                if self._entry_sl_armed[idx] and close > entry_price:
                    self._latch_exit()
                    return

        if (
            self.config.use_all_downtrend_exit
            and state["dir3"] > 0
            and state["dir2"] > 0
            and state["dir1"] > 0
            and close < open_
        ):
            self._latch_exit()
            return

        if self.config.use_avg_price_in_loss:
            avg = self._average_entry()
            if avg is not None and avg > close:
                self._latch_exit()

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        avg = float(positions[0].avg_px_open)
        return avg if avg > 0.0 else None

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._entry_prices.clear()
        self._entry_sl_armed = [False, False, False]
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _maybe_enter(self, bar: Bar, state: dict) -> None:
        layers = len(self._entry_prices)
        if layers >= MAX_LAYERS:
            return
        if layers == 0 and self.portfolio.is_net_long(self.config.instrument_id):
            return  # restart: layer count unknown, no adds to the open position
        close = state["close"]
        high = state["high"]
        st1 = state["st1"]
        dir1 = state["dir1"]
        dir2 = state["dir2"]
        dir3 = state["dir3"]

        if dir3 < 0:
            if dir2 > 0 and dir1 < 0 and layers == 0:
                self._add_layer(close)
            elif dir2 < 0 and not self._long2_fired and high >= st1 and layers < 2:
                self._long2_fired = True
                self._add_layer(close)
        elif dir1 < 0 and self._highest_green > 0.0 and not self._long3_fired:
            if high >= self._highest_green and layers < 3:
                self._long3_fired = True
                self._add_layer(close)

    def _add_layer(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_prices.append(price)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._st1.reset()
        self._st2.reset()
        self._st3.reset()
        self._highest_green = 0.0
        self._entry_prices.clear()
        self._entry_sl_armed = [False, False, False]
        self._long2_fired = False
        self._long3_fired = False
        self._exit_pending = False
