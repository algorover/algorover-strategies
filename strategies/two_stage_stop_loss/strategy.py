from __future__ import annotations

from datetime import timedelta
from enum import Enum

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import BollingerBands, MovingAverageType, Stochastics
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


STRATEGY_SLUG = "two-stage-stop-loss"


class TwoStageStopLossConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bollinger_period: PositiveInt = 20
    bollinger_stddev: PositiveFloat = 2.0
    stochastic_period: PositiveInt = 14
    stochastic_smooth_k: PositiveInt = 3
    stochastic_smooth_d: PositiveInt = 3
    oversold_threshold: PositiveFloat = 25.0
    overbought_threshold: PositiveFloat = 75.0
    take_profit_1_points: PositiveFloat = 200.0
    take_profit_2_points: PositiveFloat = 500.0
    stop_loss_points: PositiveFloat = 200.0
    use_stochastic_thresholds: bool = True
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 1000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.25
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.3


class ExitAction(Enum):
    NONE = "none"
    PARTIAL_TP1 = "partial_tp1"
    FULL_TP2 = "full_tp2"
    FULL_STOP = "full_stop"


class TwoStageStopLoss(Strategy):
    """Bollinger and stochastic reversal entries with a two-stage exit.

    Signals are calculated on a completed daily bar and executed on the next
    bar, matching the PineScript use of one-bar-lagged conditions. Half of a
    position exits at TP1. The remaining stop then moves to the entry price,
    while TP2 or the active stop closes the remainder.

    V3: a percent stop from the actual average fill is added (the preset point stop
    is far wider than the instrument price), stops latch reduce-only closes,
    reversals close first and open once flat, and a restart rebuilds the exit
    levels from ``avg_px_open``.
    """

    def __init__(self, config: TwoStageStopLossConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.stop_loss_points < 0.01:
            raise ValueError("stop_loss_points must be >= 0.01")
        if config.take_profit_2_points <= config.take_profit_1_points:
            raise ValueError("take_profit_2_points must exceed take_profit_1_points")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bollinger = BollingerBands(
            int(config.bollinger_period),
            float(config.bollinger_stddev),
            MovingAverageType.SIMPLE,
        )
        self._stochastic = Stochastics(
            int(config.stochastic_period),
            int(config.stochastic_smooth_d),
            int(config.stochastic_smooth_k),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._next_long_signal = False
        self._next_short_signal = False
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_reached = False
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
            self._advance_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        long_signal = self._next_long_signal
        short_signal = self._next_short_signal
        self._advance_indicators(bar)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending and self._latch_exit(is_long or is_short):
            return
        if is_long or is_short:
            if self._stop_hit(high, low, is_long=is_long):
                self._latch_exit(True)
                return
            if self._entry_price <= 0.0:
                # Restart: rebuild the source exit levels from the actual average fill.
                self._prepare_exit_prices(self._average_entry(), is_long=is_long)
            if self._manage_exit(high, low, is_long=is_long) is not ExitAction.NONE:
                return

        if self._has_pending() or (not long_signal and not short_signal):
            return
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if is_long or is_short:
            # Reversal: close reduce-only first, open the new side once flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def _average_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return float(positions[0].avg_px_open)

    def _advance_indicators(self, bar: Bar) -> None:
        low = bar.low.as_double()
        high = bar.high.as_double()
        close = bar.close.as_double()

        if self._stochastic.initialized:
            self._previous_k = float(self._stochastic.value_k)
            self._previous_d = float(self._stochastic.value_d)

        # Equal OHLC inputs make the Nautilus bands use the Pine close series.
        self._bollinger.update_raw(close, close, close)
        self._stochastic.update_raw(high, low, close)

        self._next_long_signal = False
        self._next_short_signal = False
        if (
            self._bollinger.initialized
            and self._stochastic.initialized
            and self._previous_k is not None
            and self._previous_d is not None
        ):
            self._next_long_signal, self._next_short_signal = self.signal_from_values(
                low=low,
                high=high,
                lower_band=float(self._bollinger.lower),
                upper_band=float(self._bollinger.upper),
                previous_k=self._previous_k,
                previous_d=self._previous_d,
                current_k=float(self._stochastic.value_k),
                current_d=float(self._stochastic.value_d),
                use_thresholds=self.config.use_stochastic_thresholds,
                oversold=float(self.config.oversold_threshold),
                overbought=float(self.config.overbought_threshold),
            )

    @staticmethod
    def signal_from_values(
        *,
        low: float,
        high: float,
        lower_band: float,
        upper_band: float,
        previous_k: float,
        previous_d: float,
        current_k: float,
        current_d: float,
        use_thresholds: bool,
        oversold: float,
        overbought: float,
    ) -> tuple[bool, bool]:
        """Return ``(long_signal, short_signal)`` for one completed bar."""
        cross_up = previous_k <= previous_d and current_k > current_d
        cross_down = previous_k >= previous_d and current_k < current_d
        long_signal = low < lower_band and cross_up
        short_signal = high > upper_band and cross_down
        if use_thresholds:
            long_signal = long_signal and current_k < oversold
            short_signal = short_signal and current_k > overbought
        return long_signal, short_signal

    @staticmethod
    def exit_action(
        *,
        high: float,
        low: float,
        is_long: bool,
        stop_price: float,
        tp1_price: float,
        tp2_price: float,
        tp1_reached: bool,
    ) -> ExitAction:
        """Return the single protective action for a completed bar."""
        stop_hit = low <= stop_price if is_long else high >= stop_price
        if stop_hit:
            return ExitAction.FULL_STOP
        tp2_hit = high >= tp2_price if is_long else low <= tp2_price
        if tp2_hit:
            return ExitAction.FULL_TP2
        tp1_hit = high >= tp1_price if is_long else low <= tp1_price
        if not tp1_reached and tp1_hit:
            return ExitAction.PARTIAL_TP1
        return ExitAction.NONE

    def _manage_exit(self, high: float, low: float, *, is_long: bool) -> ExitAction:
        action = self.exit_action(
            high=high,
            low=low,
            is_long=is_long,
            stop_price=self._stop_price,
            tp1_price=self._tp1_price,
            tp2_price=self._tp2_price,
            tp1_reached=self._tp1_reached,
        )
        if action is ExitAction.FULL_STOP:
            self._latch_exit(True)
            self._clear_exit_state()
        elif action is ExitAction.FULL_TP2:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exit_state()
        elif action is ExitAction.PARTIAL_TP1:
            self._reduce_half(is_long=is_long)
            self._tp1_reached = True
            self._stop_price = self._entry_price
        return action

    def _prepare_exit_prices(self, entry_price: float, *, is_long: bool) -> None:
        direction = 1.0 if is_long else -1.0
        self._entry_price = entry_price
        self._stop_price = entry_price - direction * float(self.config.stop_loss_points)
        self._tp1_price = entry_price + direction * float(self.config.take_profit_1_points)
        self._tp2_price = entry_price + direction * float(self.config.take_profit_2_points)
        self._tp1_reached = False

    def _reduce_half(self, *, is_long: bool) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        raw_quantity = positions[0].quantity.as_double() / 2.0
        try:
            quantity = self.instrument.make_qty(raw_quantity, round_down=True)
        except ValueError:
            return
        if quantity.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL if is_long else OrderSide.BUY,
                quantity=quantity,
                reduce_only=True,
            ),
        )

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _open(self, side: OrderSide, price: float) -> None:
        """Arm the source exit levels from the signal close and submit a sized opening order."""
        self._prepare_exit_prices(price, is_long=side == OrderSide.BUY)
        quantity = self._qty(price)
        if quantity is None:
            self._clear_exit_state()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size one opening order from the Runtime snapshot (current equity, gross, reservations)."""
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
        self._open(*entry)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress; no entry on this path.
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

    def _on_flat(self) -> None:
        self._clear_exit_state()

    def _clear_exit_state(self) -> None:
        self._entry_price = 0.0
        self._stop_price = 0.0
        self._tp1_price = 0.0
        self._tp2_price = 0.0
        self._tp1_reached = False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._bollinger.reset()
        self._stochastic.reset()
        self._previous_k = None
        self._previous_d = None
        self._next_long_signal = False
        self._next_short_signal = False
        self._clear_exit_state()
