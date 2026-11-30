from __future__ import annotations

from datetime import timedelta
from typing import Literal

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


SignalSide = Literal[-1, 0, 1]
STRATEGY_SLUG = "dmi-rsi-trend-following"


class WilderRma:
    """Pine-compatible running moving average seeded by a simple average."""

    def __init__(self, period: int) -> None:
        if period <= 0:
            raise ValueError("period must be positive")
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []

    def update(self, value: float) -> float | None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return self.value
        self.value = ((self.period - 1) * self.value + value) / self.period
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()


class SourceDmi:
    """Reproduce the source DMI with separate DI and ADX Wilder periods."""

    def __init__(self, di_length: int, adx_smoothing: int) -> None:
        self._tr = WilderRma(di_length)
        self._plus_dm = WilderRma(di_length)
        self._minus_dm = WilderRma(di_length)
        self._adx = WilderRma(adx_smoothing)
        self._previous_high: float | None = None
        self._previous_low: float | None = None
        self._previous_close: float | None = None
        self.plus: float | None = None
        self.minus: float | None = None
        self.adx: float | None = None

    @property
    def initialized(self) -> bool:
        return self.adx is not None

    def update(self, high: float, low: float, close: float) -> None:
        if self._previous_close is None:
            self._tr.update(high - low)
        else:
            true_range = max(
                high - low,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
            tr_rma = self._tr.update(true_range)
            up = high - self._previous_high  # type: ignore[operator]
            down = self._previous_low - low  # type: ignore[operator]
            plus_rma = self._plus_dm.update(up if up > down and up > 0.0 else 0.0)
            minus_rma = self._minus_dm.update(down if down > up and down > 0.0 else 0.0)
            if tr_rma and plus_rma is not None and minus_rma is not None:
                self.plus = 100.0 * plus_rma / tr_rma
                self.minus = 100.0 * minus_rma / tr_rma
                total = self.plus + self.minus
                dx = 100.0 * abs(self.plus - self.minus) / (total if total else 1.0)
                self.adx = self._adx.update(dx)
        self._previous_high = high
        self._previous_low = low
        self._previous_close = close

    def reset(self) -> None:
        self._tr.reset()
        self._plus_dm.reset()
        self._minus_dm.reset()
        self._adx.reset()
        self._previous_high = None
        self._previous_low = None
        self._previous_close = None
        self.plus = None
        self.minus = None
        self.adx = None


def source_signal(
    *,
    rsi: float,
    adx: float,
    plus_di: float,
    minus_di: float,
    rsi_overbought: float,
    rsi_oversold: float,
    adx_threshold: float,
) -> SignalSide:
    """Return the source target side using strict Pine comparisons."""
    if rsi < rsi_oversold and adx > adx_threshold and minus_di > plus_di:
        return 1
    if rsi > rsi_overbought and adx > adx_threshold and plus_di > minus_di:
        return -1
    return 0


def source_stop_price(
    *,
    side: SignalSide,
    average_entry: float,
    trailing_stop_loss_factor: float,
) -> float:
    """Return the fixed entry-price stop used by the source strategy."""
    if side == 1:
        return average_entry * (1.0 - trailing_stop_loss_factor / 100.0)
    if side == -1:
        return average_entry * (1.0 + trailing_stop_loss_factor / 100.0)
    raise ValueError("side must be -1 or 1")


class DmiRsiTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the representable defaults from FMZ 439994.

    The legacy fixed ``quantity`` input is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target
    opening notional, capped by Runtime current equity.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    adx_smoothing: PositiveInt = 14
    di_length: PositiveInt = 14
    trailing_stop_loss_factor: PositiveFloat = 0.5
    rsi_length: PositiveInt = 14
    rsi_overbought: float = 70.0
    rsi_oversold: float = 30.0
    adx_threshold: float = 20.0
    warmup_days: PositiveInt = 2
    trade_start_ns: PositiveInt = 1
    initial_capital: PositiveFloat = 10000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0189
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.025


class DmiRsiTrendFollowingStrategy(Strategy):
    """Bar-close DMI and RSI strategy with source-direction entries and fixed stops."""

    def __init__(self, config: DmiRsiTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.001 <= config.trailing_stop_loss_factor < 100.0:
            raise ValueError("trailing_stop_loss_factor must be in [0.001, 100)")
        if not config.rsi_oversold < config.rsi_overbought:
            raise ValueError("rsi_oversold must be below rsi_overbought")
        self.instrument: Instrument | None = None
        self.rsi = RelativeStrengthIndex(config.rsi_length, ma_type=MovingAverageType.WILDER)
        self.dmi = SourceDmi(config.di_length, config.adx_smoothing)
        self._observed_side: SignalSide = 0
        self._exit_pending = False
        self._pending_reversal: SignalSide = 0
        self._last_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        close = bar.close.as_double()
        self.rsi.update_raw(close)
        self.dmi.update(bar.high.as_double(), bar.low.as_double(), close)
        self._last_close = close
        if not allow_orders:
            return

        current_side = self._current_side()
        # Risk exit runs before indicator readiness and pending-order checks.
        if self._exit_pending or self._stop_breached(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if not self.rsi.initialized or not self.dmi.initialized:
            return

        if current_side != 0:
            self._pending_reversal = 0
        if current_side != self._observed_side:
            self.cancel_all_orders(self.config.instrument_id)
            if current_side != 0:
                self._submit_stop(current_side)
            self._observed_side = current_side

        assert self.dmi.adx is not None
        assert self.dmi.plus is not None
        assert self.dmi.minus is not None
        target = source_signal(
            rsi=self.rsi.value * 100.0,
            adx=self.dmi.adx,
            plus_di=self.dmi.plus,
            minus_di=self.dmi.minus,
            rsi_overbought=self.config.rsi_overbought,
            rsi_oversold=self.config.rsi_oversold,
            adx_threshold=self.config.adx_threshold,
        )
        if target == 0 or target == current_side or self._has_pending_orders():
            return
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            # Close-then-open reversal: the replacement opening is sized only
            # after the reduce-only close has left the account flat.
            self._pending_reversal = target
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_reversal = 0
        self._submit_entry(target, close)

    def _latch_risk_exit(self, current_side: SignalSide) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _stop_breached(self, bar: Bar, current_side: SignalSide) -> bool:
        """Return whether the bar traded through the source stop of the actual position."""
        if current_side == 0:
            return False
        average_entry = self._average_entry()
        if average_entry is None:
            return True
        stop = source_stop_price(
            side=current_side,
            average_entry=average_entry,
            trailing_stop_loss_factor=self.config.trailing_stop_loss_factor,
        )
        if current_side == 1:
            return bar.low.as_double() <= stop
        return bar.high.as_double() >= stop

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_position_closed(self, event) -> None:
        """Open the pending reversal once the reduce-only close has flattened the account."""
        target = self._pending_reversal
        if target == 0 or self._exit_pending or self._last_close is None:
            return
        if self._current_side() != 0 or self._has_pending_orders():
            return
        self._pending_reversal = 0
        self._submit_entry(target, self._last_close)

    def _current_side(self) -> SignalSide:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending_orders(self) -> bool:
        """Return whether an inflight order or an open opening order exists."""
        if self.cache.orders_inflight(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        ):
            return True
        return any(
            not order.is_reduce_only
            for order in self.cache.orders_open(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _submit_entry(self, target: SignalSide, price: float) -> None:
        """Submit one managed opening order from a flat account."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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

    def _submit_stop(self, side: SignalSide) -> None:
        """Submit the source stop after the filled position exposes its average price."""
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        position = positions[0]
        stop_price_value = source_stop_price(
            side=side,
            average_entry=float(position.avg_px_open),
            trailing_stop_loss_factor=self.config.trailing_stop_loss_factor,
        )
        try:
            quantity = self.instrument.make_qty(position.quantity.as_double(), round_down=True)
            stop_price = self.instrument.make_price(stop_price_value)
        except ValueError:
            self.log.warning("Stop order violates instrument precision")
            return
        exit_side = OrderSide.SELL if side == 1 else OrderSide.BUY
        order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self._pending_reversal = 0
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.rsi.reset()
        self.dmi.reset()
        self._observed_side = 0
        self._exit_pending = False
        self._pending_reversal = 0
        self._last_close = None
