from __future__ import annotations

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "vstop-cloud-cross-flip"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    def update(self, high: float, low: float, close: float) -> None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


class VolatilityStop:
    """Pine v5 volStop state machine."""

    def __init__(self, length: int, multiplier: float) -> None:
        self.multiplier = multiplier
        self.atr = WilderAtr(length)
        self.value: float | None = None
        self.is_uptrend: bool | None = None
        self._maximum: float | None = None
        self._minimum: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None and self.is_uptrend is not None

    def update(self, *, high: float, low: float, close: float) -> None:
        maximum = max(self._maximum if self._maximum is not None else close, close)
        minimum = min(self._minimum if self._minimum is not None else close, close)
        self.atr.update(high, low, close)
        if self.atr.value is None:
            self._maximum = maximum
            self._minimum = minimum
            return

        previous_uptrend = self.is_uptrend if self.is_uptrend is not None else True
        stop = (
            maximum - self.multiplier * self.atr.value
            if previous_uptrend
            else minimum + self.multiplier * self.atr.value
        )
        previous_stop = self.value if self.value is not None else stop
        candidate = max(previous_stop, stop) if previous_uptrend else min(previous_stop, stop)
        is_uptrend = close - candidate >= 0.0
        trend_changed = self.is_uptrend is not None and is_uptrend != previous_uptrend

        self._maximum = close if trend_changed else maximum
        self._minimum = close if trend_changed else minimum
        if trend_changed:
            self.value = (
                self._maximum - self.multiplier * self.atr.value
                if is_uptrend
                else self._minimum + self.multiplier * self.atr.value
            )
        else:
            self.value = candidate
        self.is_uptrend = is_uptrend

    def reset(self) -> None:
        self.atr.reset()
        self.value = None
        self.is_uptrend = None
        self._maximum = None
        self._minimum = None


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class VstopCloudCrossFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    big_length: PositiveInt = 60
    big_factor: PositiveFloat = 3.0
    small_length: PositiveInt = 60
    small_factor: PositiveFloat = 1.5
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class VstopCloudCrossFlip(Strategy):
    """Dual volatility-stop cloud crossover long/short flip.

    FMZ index 4814 (Volatility-Stop-Cloud-Strategy-with-Moving-Average-Crossover-System.md).
    Pine: ``ta.crossover(vStop2, vStop)`` long, ``ta.crossunder(vStop2, vStop)`` short.
    Rainbow RSI plot colors omitted. Source chart TF 3h remapped to 1h (Binance no 3h);
    ATR lengths scaled 20→60 to preserve lookback window.
    V3: opening size is ``order_fraction`` of ``initial_capital`` x ``leverage`` under the
    Runtime exposure cap; a flip closes reduce-only first and opens the new side once flat.
    ``stop_loss_pct`` (not in the source) exits from the actual average fill with a latch.
    """

    def __init__(self, config: VstopCloudCrossFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.signal_bar_type = config.bar_type
        self._big_vstop = VolatilityStop(int(config.big_length), float(config.big_factor))
        self._small_vstop = VolatilityStop(int(config.small_length), float(config.small_factor))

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None:
            return
        if self._has_pending():
            return
        long_sig, short_sig = signals
        price = bar.close.as_double()
        side = None
        if long_sig:
            if not is_long:
                side = OrderSide.BUY
        elif short_sig and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if is_long or is_short:
            # Close first; the new side opens only once actually flat with nothing pending.
            self._deferred_entry = (side, price)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        self._enter(side, price)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prior_big = self._big_vstop.value
        prior_small = self._small_vstop.value
        self._big_vstop.update(high=high, low=low, close=close)
        self._small_vstop.update(high=high, low=low, close=close)
        if (
            not trade
            or not self._big_vstop.initialized
            or not self._small_vstop.initialized
            or prior_big is None
            or prior_small is None
        ):
            return None

        cross_up = crossed_over(
            prior_small,
            prior_big,
            float(self._small_vstop.value),
            float(self._big_vstop.value),
        )
        cross_dn = crossed_under(
            prior_small,
            prior_big,
            float(self._small_vstop.value),
            float(self._big_vstop.value),
        )
        return cross_up, cross_dn

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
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

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._on_flat()
        if self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _on_flat(self) -> None:
        """Hook for clearing per-position state once the position is closed."""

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._big_vstop.reset()
        self._small_vstop.reset()
