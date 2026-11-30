from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "simple-price-momentum"


class SimplePriceMomentumConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    consecutive_orders: bool = False
    stop_loss_ticks: PositiveInt = 250
    reward_risk: PositiveInt = 10
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 20000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def _swma(closes: deque[float]) -> float | None:
    """Return Pine's fixed four-value symmetrically weighted moving average."""

    if len(closes) < 4:
        return None
    oldest, previous_two, previous, current = closes
    return (oldest + 2.0 * previous_two + 2.0 * previous + current) / 6.0


def _exit_offsets(stop_loss_ticks: int, reward_risk: int) -> tuple[int, int]:
    """Return take-profit and stop-loss ticks in the FMZ call's actual order.

    The source passes ``stopLoss`` to Pine's ``profit`` argument and passes
    ``rewardRisk * stopLoss`` to ``loss``. The names shown in the source are
    therefore opposite to the effective exit distances.
    """

    return stop_loss_ticks, stop_loss_ticks * reward_risk


class _PriceMomentumState:
    """Maintain session VWAP and the source's persistent long-signal state."""

    def __init__(self, consecutive_orders: bool) -> None:
        self._consecutive_orders = consecutive_orders
        self._closes: deque[float] = deque(maxlen=4)
        self._session_key: str | None = None
        self._price_volume_sum = 0.0
        self._volume_sum = 0.0
        self._previous_vwap_long: bool | None = None
        self._previous_swma_long: bool | None = None
        self._saved_long = False
        self._previous_start_long = False

    def update(self, close: float, volume: float, session_key: str) -> bool:
        """Advance one bar and return whether the source emits a long entry."""

        if session_key != self._session_key:
            self._session_key = session_key
            self._price_volume_sum = 0.0
            self._volume_sum = 0.0

        self._closes.append(close)
        self._price_volume_sum += close * volume
        self._volume_sum += volume
        swma_value = _swma(self._closes)
        vwap_value = (
            self._price_volume_sum / self._volume_sum
            if self._volume_sum > 0.0
            else None
        )

        swma_long = close > swma_value if swma_value is not None else None
        vwap_long = close > vwap_value if vwap_value is not None else None
        trigger_long = bool(
            vwap_long is True
            and self._previous_vwap_long is False
            and swma_long is False
            and self._previous_swma_long is False
        )

        if trigger_long:
            self._saved_long = True
        elif vwap_long is False:
            self._saved_long = False

        start_long = self._saved_long and swma_long is True
        signal = start_long and (
            self._consecutive_orders or not self._previous_start_long
        )
        self._previous_start_long = start_long
        self._previous_vwap_long = vwap_long
        self._previous_swma_long = swma_long
        return signal

    def reset(self) -> None:
        self.__init__(self._consecutive_orders)


class SimplePriceMomentum(Strategy):
    """Trade the FMZ long-only SWMA and session-VWAP momentum sequence.

    Pine's source uses one-hour bars, a session-resetting close-price VWAP, and
    a fixed four-bar SWMA. Entry signals are submitted as market orders. The
    effective take-profit and stop-loss tick offsets are measured from the actual
    average entry price of the open position (``avg_px_open``), so they are rebuilt
    from the cache after a restart.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. Exits close reduce-only and latch (cancel open orders, keep
    closing) until actually flat with nothing pending; a net position without a strategy
    position record is closed rather than held unprotected.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, exits anchored to the actual
    average entry price and exit latch.
    """

    def __init__(self, config: SimplePriceMomentumConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._state = _PriceMomentumState(config.consecutive_orders)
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
            self._advance(data, emit_signal=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        exit_hit = in_position and (
            not is_long or self._exit_hit(high=bar.high.as_double(), low=bar.low.as_double())
        )
        exiting = False
        if self._exit_pending or exit_hit:
            exiting = self._latch_exit(in_position)
            is_long = in_position = False

        signal = self._advance(bar, emit_signal=True)
        if exiting or not signal or in_position or self._has_pending():
            return

        quantity = self._qty(bar.close.as_double())
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _advance(self, bar: Bar, *, emit_signal: bool) -> bool:
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, timezone.utc)
        signal = self._state.update(
            close=bar.close.as_double(),
            volume=bar.volume.as_double(),
            session_key=timestamp.date().isoformat(),
        )
        return signal if emit_signal else False

    def _exit_prices(self, entry_price: float) -> tuple[float, float]:
        """Return ``(take_profit, stop)`` prices from the actual average entry."""
        assert self.instrument is not None
        tick_size = self.instrument.price_increment.as_double()
        take_profit_ticks, stop_loss_ticks = _exit_offsets(
            int(self.config.stop_loss_ticks),
            int(self.config.reward_risk),
        )
        return (
            entry_price + take_profit_ticks * tick_size,
            entry_price - stop_loss_ticks * tick_size,
        )

    def _exit_hit(self, *, high: float, low: float) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        take_profit, stop = self._exit_prices(entry)
        return high >= take_profit or low <= stop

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._state.reset()
        self._exit_pending = False
