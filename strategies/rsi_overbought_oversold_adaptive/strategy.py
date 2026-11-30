from __future__ import annotations

from datetime import UTC, datetime, timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-overbought-oversold-adaptive"


def _entry_signal(
    rsi: float,
    hour: int,
    oversold: float,
    overbought: float,
    start_hour: int,
    end_hour: int,
) -> OrderSide | None:
    """Return the source threshold signal during its UTC trading window."""
    if not start_hour <= hour < end_hour:
        return None
    if rsi < oversold:
        return OrderSide.BUY
    if rsi > overbought:
        return OrderSide.SELL
    return None


def _risk_levels(
    close: float,
    side: OrderSide,
    stop_loss_fraction: float,
    take_profit_fraction: float,
) -> tuple[float, float]:
    """Return stop and target prices anchored to the source signal close."""
    if side == OrderSide.BUY:
        return (
            close * (1.0 - stop_loss_fraction),
            close * (1.0 + take_profit_fraction),
        )
    return (
        close * (1.0 + stop_loss_fraction),
        close * (1.0 - take_profit_fraction),
    )


class RsiOverboughtOversoldAdaptiveConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    overbought_level: PositiveFloat = 70.0
    oversold_level: PositiveFloat = 30.0
    stop_loss_fraction: PositiveFloat = 0.01
    take_profit_fraction: PositiveFloat = 0.02
    trading_start_hour_utc: int = 6
    trading_end_hour_utc: int = 17
    warmup_days: PositiveInt = 1
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.1
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.12


class RsiOverboughtOversoldAdaptive(Strategy):
    """One-minute RSI reversal strategy with close-anchored risk levels.

    The source evaluates RSI on every chart bar, enters below the oversold
    threshold or above the overbought threshold, and permits opposite signals
    to reverse the net position. Exit levels are refreshed on every qualifying
    signal and remain active outside the entry window.

    The port compares the Nautilus RSI value (0-1 scale) with the 0-100 thresholds;
    that signal logic is kept unchanged (owner decision), so with the preset levels
    every in-window bar is a long signal and the short branch cannot fire.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``allocation_fraction``). An opposite signal closes reduce-only first
    and opens only in ``on_position_closed`` once flat with nothing pending (the port
    reversed with one netting order). Because the close-anchored levels are re-anchored on
    every qualifying signal, a ``stop_loss_pct`` stop from the actual average fill is added;
    it, or a net position without a strategy position record, cancels orders and latches
    reduce-only closes until actually flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: RsiOverboughtOversoldAdaptiveConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if not 0.0001 <= config.stop_loss_fraction < 1.0:
            raise ValueError("stop_loss_fraction must be in [0.0001, 1)")
        if config.take_profit_fraction >= 1.0:
            raise ValueError("take_profit_fraction must be less than 1")
        if not 0 <= config.trading_start_hour_utc <= 23:
            raise ValueError("trading_start_hour_utc must be between 0 and 23")
        if not 1 <= config.trading_end_hour_utc <= 24:
            raise ValueError("trading_end_hour_utc must be between 1 and 24")
        if config.trading_start_hour_utc >= config.trading_end_hour_utc:
            raise ValueError("trading_start_hour_utc must precede trading_end_hour_utc")

        self.instrument: Instrument | None = None
        self._rsi = RelativeStrengthIndex(
            int(config.rsi_length),
            ma_type=MovingAverageType.WILDER,
        )
        self._exit_side: OrderSide | None = None
        self._stop_price: float | None = None
        self._target_price: float | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._rsi.update_raw(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        in_position = (
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
        )
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            self._clear_exit()
            if self._latch_exit(in_position):
                self._rsi.update_raw(bar.close.as_double())
                return

        if self._exit_was_hit(bar):
            self._close_position()
            self._clear_exit()
            return

        self._rsi.update_raw(bar.close.as_double())
        if not self._rsi.initialized:
            return

        hour = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, UTC).hour
        signal = _entry_signal(
            float(self._rsi.value),
            hour,
            float(self.config.oversold_level),
            float(self.config.overbought_level),
            self.config.trading_start_hour_utc,
            self.config.trading_end_hour_utc,
        )
        if signal is None:
            return

        close = bar.close.as_double()
        self._stop_price, self._target_price = _risk_levels(
            close,
            signal,
            float(self.config.stop_loss_fraction),
            float(self.config.take_profit_fraction),
        )
        self._exit_side = signal
        self._submit_target(signal, close)

    def _exit_was_hit(self, bar: Bar) -> bool:
        if (
            self._exit_side is None
            or self._stop_price is None
            or self._target_price is None
        ):
            return False
        instrument_id = self.config.instrument_id
        if self._exit_side == OrderSide.BUY:
            if not self.portfolio.is_net_long(instrument_id):
                return False
            return (
                bar.low.as_double() <= self._stop_price
                or bar.high.as_double() >= self._target_price
            )
        if not self.portfolio.is_net_short(instrument_id):
            return False
        return (
            bar.high.as_double() >= self._stop_price
            or bar.low.as_double() <= self._target_price
        )

    def _submit_target(self, side: OrderSide, price: float) -> None:
        if self._has_pending():
            return
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if is_long or is_short:
            self._flip(side, price)
        else:
            self._enter(side, price)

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

    def _flip(self, side: OrderSide, price: float) -> None:
        """Close the opposite position first; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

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

    def _has_pending(self) -> bool:
        instrument_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _close_position(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _clear_exit(self) -> None:
        self._exit_side = None
        self._stop_price = None
        self._target_price = None

    def on_stop(self) -> None:
        self._deferred_entry = None
        self._close_position()
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._clear_exit()
        self._exit_pending = False
        self._deferred_entry = None
