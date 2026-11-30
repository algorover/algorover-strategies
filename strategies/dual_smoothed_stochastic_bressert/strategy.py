from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-smoothed-stochastic-bressert"


class DualSmoothedStochasticBressertStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the double-smoothed stochastic Bressert strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    pds: PositiveInt = 10
    ema_length: PositiveInt = 9
    trigger_length: PositiveInt = 5
    overbought: PositiveFloat = 80.0
    oversold: PositiveFloat = 20.0
    reverse: bool = False
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.7671


class _PineEma:
    """Calculate an EMA using Pine's first-value initialization."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _DssBressert:
    """Maintain both stochastic windows and their three EMA stages."""

    def __init__(self, pds: int, ema_length: int, trigger_length: int) -> None:
        self.pds = pds
        self.highs: deque[float] = deque(maxlen=pds)
        self.lows: deque[float] = deque(maxlen=pds)
        self.precalcs: deque[float] = deque(maxlen=pds)
        self.precalc_ema = _PineEma(ema_length)
        self.dss_ema = _PineEma(ema_length)
        self.trigger_ema = _PineEma(trigger_length)

    @staticmethod
    def _stochastic(value: float, highest: float, lowest: float) -> float:
        span = highest - lowest
        return 0.0 if span == 0.0 else 100.0 * (value - lowest) / span

    def update(self, high: float, low: float, close: float) -> tuple[float, float] | None:
        """Return DSS and trigger values once both stochastic windows are ready."""
        self.highs.append(high)
        self.lows.append(low)
        if len(self.highs) < self.pds:
            return None

        raw_stochastic = self._stochastic(close, max(self.highs), min(self.lows))
        precalc = self.precalc_ema.update(raw_stochastic)
        self.precalcs.append(precalc)
        if len(self.precalcs) < self.pds:
            return None

        normalized_precalc = self._stochastic(precalc, max(self.precalcs), min(self.precalcs))
        dss = self.dss_ema.update(normalized_precalc)
        trigger = self.trigger_ema.update(dss)
        return dss, trigger

    def reset(self) -> None:
        self.highs.clear()
        self.lows.clear()
        self.precalcs.clear()
        self.precalc_ema.reset()
        self.dss_ema.reset()
        self.trigger_ema.reset()


class DualSmoothedStochasticBressertStrategy(Strategy):
    """Trade the latched FMZ DSS Bressert direction at bar close.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot (replacing the fixed trade_size and the 2x netting
    reversal). A direction change closes the open position reduce-only first and defers
    the new entry until ``on_position_closed`` proves the account flat with no pending
    orders. The added ``stop_loss_pct`` loss exit (not in the source) closes reduce-only
    when a completed bar breaches the percentage from the actual average entry price,
    latches until flat with nothing pending, and blocks re-entry in the stopped
    direction until the latched signal changes.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: DualSmoothedStochasticBressertStrategyConfig) -> None:
        super().__init__(config)
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")

        self.instrument: Instrument | None = None
        self.indicator = _DssBressert(config.pds, config.ema_length, config.trigger_length)
        self.position_signal = 0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stopped_signal = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_signal(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        signal = self._update_signal(bar)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        current_direction = self._current_direction()
        in_position = current_direction != 0
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=current_direction > 0,
        )
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._stopped_signal = current_direction
            if self._latch_exit(in_position):
                return
            current_direction = 0
        if self._stopped_signal != 0 and signal != self._stopped_signal:
            self._stopped_signal = 0
        if signal == 0 or signal == current_direction or signal == self._stopped_signal:
            return
        if self._has_pending():
            return

        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        close = bar.close.as_double()
        if current_direction != 0:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _update_signal(self, bar: Bar) -> int:
        values = self.indicator.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if values is None:
            return self.position_signal

        dss, trigger = values
        self.position_signal = self._next_signal(
            previous=self.position_signal,
            dss=dss,
            trigger=trigger,
            overbought=self.config.overbought,
            oversold=self.config.oversold,
            reverse=self.config.reverse,
        )
        return self.position_signal

    @staticmethod
    def _next_signal(
        *,
        previous: int,
        dss: float,
        trigger: float,
        overbought: float,
        oversold: float,
        reverse: bool,
    ) -> int:
        """Return the latched FMZ direction, including its optional reversal."""
        if trigger < dss and trigger < oversold:
            source_signal = -1
        elif trigger > dss and trigger > overbought:
            source_signal = 1
        else:
            source_signal = -previous if reverse else previous
        return -source_signal if reverse else source_signal

    def _current_direction(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.indicator.reset()
        self.position_signal = 0
        self._exit_pending = False
        self._deferred_entry = None
        self._stopped_signal = 0
