from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class _WilderRma:
    """Pine-compatible RMA seeded with a simple moving average."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) < self.length:
                return None
            self.value = sum(self._seed) / self.length
            self._seed.clear()
        else:
            self.value = ((self.length - 1) * self.value + value) / self.length
        return self.value


class _ErgodicCsi:
    """Calculate CSI and return the persistent Pine position signal."""

    def __init__(
        self,
        *,
        r: int,
        adx_length: int,
        big_point_value: float,
        smoothing_length: int,
        sell_zone: float,
        buy_zone: float,
        reverse: bool,
    ) -> None:
        self._k = 100.0 * (big_point_value / sqrt(r) / 155.0)
        self._adx_length = adx_length
        self._sell_zone = sell_zone
        self._buy_zone = buy_zone
        self._reverse = reverse
        self._tr_rma = _WilderRma(adx_length)
        self._plus_rma = _WilderRma(adx_length)
        self._minus_rma = _WilderRma(adx_length)
        self._adx_rma = _WilderRma(adx_length)
        self._csi_values: deque[float] = deque(maxlen=smoothing_length)
        self._smoothing_length = smoothing_length
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self._previous_adx: float | None = None
        self.position_signal = 0
        self.last_csi: float | None = None
        self.last_smoothed_csi: float | None = None

    def update(self, high: float, low: float, close: float) -> int | None:
        """Return -1, 0, or 1 after all source indicators are initialized."""
        if self._previous_high is None:
            self._previous_high = high
            self._previous_low = low
            self._previous_close = close
            return None

        assert self._previous_low is not None
        assert self._previous_close is not None
        up = high - self._previous_high
        down = self._previous_low - low
        true_range = max(
            high - low,
            abs(high - self._previous_close),
            abs(low - self._previous_close),
        )
        plus_dm = up if up > down and up > 0.0 else 0.0
        minus_dm = down if down > up and down > 0.0 else 0.0
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

        trur = self._tr_rma.update(true_range)
        plus_rma = self._plus_rma.update(plus_dm)
        minus_rma = self._minus_rma.update(minus_dm)
        if trur is None or plus_rma is None or minus_rma is None:
            return None

        plus = 0.0 if trur == 0.0 else 100.0 * plus_rma / trur
        minus = 0.0 if trur == 0.0 else 100.0 * minus_rma / trur
        strength_sum = plus + minus
        dx = abs(plus - minus) / (1.0 if strength_sum == 0.0 else strength_sum)
        adx_rma = self._adx_rma.update(dx)
        if adx_rma is None:
            return None

        adx = 100.0 * adx_rma
        if self._previous_adx is None:
            self._previous_adx = adx
            return None
        adxr = (adx + self._previous_adx) * 0.5
        self._previous_adx = adx

        residual = self._k * adxr * true_range / self._adx_length
        csi = residual / close if close > 0.0 else 0.0
        self.last_csi = csi
        self._csi_values.append(csi)
        if len(self._csi_values) < self._smoothing_length:
            return None

        smoothed = sum(self._csi_values) / self._smoothing_length
        self.last_smoothed_csi = smoothed
        if smoothed > self._buy_zone:
            self.position_signal = 1
        elif smoothed <= self._sell_zone:
            self.position_signal = -1

        if self._reverse:
            return -self.position_signal
        return self.position_signal


STRATEGY_SLUG = "momentum-direction-divergence"


class MomentumDirectionDivergenceConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    r: PositiveInt = 32
    adx_length: PositiveInt = 1
    big_point_value: PositiveFloat = 1.0
    smoothing_length: PositiveInt = 5
    sell_zone: PositiveFloat = 0.004
    buy_zone: PositiveFloat = 0.024
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0011


class MomentumDirectionDivergence(Strategy):
    """Trade the persistent Ergodic CSI direction from FMZ strategy 436767.

    The source uses daily bars, one contract per entry, and no protective exit.
    A signal beyond the opposite zone reverses the current net position.

    Strategy Refactor V3: the source fixed one-unit quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot
    (``order_fraction`` maps one HYPE at the benchmark-window median daily close).
    A reversal closes reduce-only first and opens the opposite side only once
    ``on_position_closed`` proves the account flat with nothing pending (same bar
    only). An added ``stop_loss_pct`` loss exit (not in the source) closes
    reduce-only when a completed bar breaches the percentage from the actual
    average entry price, then latches (cancel open orders, keep closing) until
    flat with nothing pending. A net position without a strategy position record
    (for example after a restart) is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open
    reversal, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: MomentumDirectionDivergenceConfig) -> None:
        super().__init__(config)
        if config.sell_zone >= config.buy_zone:
            raise ValueError("sell_zone must be less than buy_zone")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._indicator = self._new_indicator()
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _new_indicator(self) -> _ErgodicCsi:
        return _ErgodicCsi(
            r=int(self.config.r),
            adx_length=int(self.config.adx_length),
            big_point_value=float(self.config.big_point_value),
            smoothing_length=int(self.config.smoothing_length),
            sell_zone=float(self.config.sell_zone),
            buy_zone=float(self.config.buy_zone),
            reverse=bool(self.config.reverse),
        )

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        target = self._advance(bar)
        self._trade(bar, target)

    def _trade(self, bar: Bar, target: int | None) -> None:
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if target is None or self._has_pending():
            return

        close = bar.close.as_double()
        if target == 1 and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif target == -1 and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the current net position; the opposite entry waits until actually flat."""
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average entry, scaled by 100 to avoid float misses."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Missing strategy position record (e.g. after a restart): exit, never hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _advance(self, bar: Bar) -> int | None:
        return self._indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _quantity(self, price: float, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                strategy_size_multiplier=strategy_size_multiplier,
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
        self._indicator = self._new_indicator()
        self._exit_pending = False
        self._deferred_entry = None
