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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "obv-cci-trend-following"


def pine_cci(values: tuple[float, ...]) -> float | None:
    """Return Pine-compatible CCI for a complete source window."""
    if not values:
        raise ValueError("values must not be empty")
    mean = sum(values) / len(values)
    mean_deviation = sum(abs(value - mean) for value in values) / len(values)
    if mean_deviation == 0.0:
        return None
    return (values[-1] - mean) / (0.015 * mean_deviation)


def crossover_signals(
    *,
    previous_obv: float,
    previous_ema: float,
    current_obv: float,
    current_ema: float,
    previous_cci_green: bool,
) -> tuple[bool, bool]:
    """Return long and short signals using the prior bar's CCI color."""
    crossed_up = current_obv > current_ema and previous_obv <= previous_ema
    crossed_down = current_obv < current_ema and previous_obv >= previous_ema
    return crossed_up and previous_cci_green, crossed_down and not previous_cci_green


class ObvCciTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    cci_length: PositiveInt = 20
    cci_threshold: float = 0.0
    ema_length: PositiveInt = 13
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 45
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class ObvCciTrendFollowing(Strategy):
    """Trade OBV and its EMA crossovers filtered by prior-bar CCI.

    This ports FMZ strategy 442364. The source runs on daily bars, accumulates
    signed bar volume into OBV, and enters long or short on opposite OBV/EMA
    crossovers. An opposite entry reverses the current net position. The source
    defines no independent exits, stop loss, or take profit.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_quantity``). A reversal closes the
    open position reduce-only first and opens only in ``on_position_closed`` once flat
    with no pending orders. Because the source has no loss exit, ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) is checked on every completed signal bar;
    it cancels open orders and closes reduce-only, latching until flat with nothing
    pending. A net position without a strategy position record is closed through the
    same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: ObvCciTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._cci_values: deque[float] = deque(maxlen=int(config.cci_length))
        self._obv_ema = ExponentialMovingAverage(int(config.ema_length))
        self._obv = 0.0
        self._previous_close: float | None = None
        self._previous_obv: float | None = None
        self._previous_ema: float | None = None
        self._previous_cci_green: bool | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        enter_long, enter_short = signals
        close = bar.close.as_double()

        side = None
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        if self._previous_close is not None:
            if close > self._previous_close:
                self._obv += volume
            elif close < self._previous_close:
                self._obv -= volume
        self._previous_close = close

        self._obv_ema.update_raw(self._obv)
        current_ema = float(self._obv_ema.value)
        self._cci_values.append(close)
        cci = (
            pine_cci(tuple(self._cci_values))
            if len(self._cci_values) == int(self.config.cci_length)
            else None
        )
        current_cci_green = cci is not None and cci >= float(self.config.cci_threshold)

        signals: tuple[bool, bool] | None = None
        if (
            self._obv_ema.initialized
            and self._previous_obv is not None
            and self._previous_ema is not None
            and self._previous_cci_green is not None
        ):
            signals = crossover_signals(
                previous_obv=self._previous_obv,
                previous_ema=self._previous_ema,
                current_obv=self._obv,
                current_ema=current_ema,
                previous_cci_green=self._previous_cci_green,
            )

        self._previous_obv = self._obv
        self._previous_ema = current_ema
        self._previous_cci_green = current_cci_green
        if signals is None:
            return None
        return signals if trade else (False, False)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _quantity(self, price: float):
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

    def on_reset(self) -> None:
        self._cci_values.clear()
        self._obv_ema.reset()
        self._obv = 0.0
        self._previous_close = None
        self._previous_obv = None
        self._previous_ema = None
        self._previous_cci_green = None
        self._exit_pending = False
        self._deferred_entry = None
