from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-timeframe-stochastic-momentum-trading-strategy"


class DualTimeframeStochasticMomentumTradingStrategyConfig(
    ManagedStrategyConfig, frozen=True, kw_only=True,
):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_period: PositiveInt = 14
    stoch_k_smoothing: PositiveInt = 3
    stoch_d_period: PositiveInt = 3
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    take_profit_pct: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class DualTimeframeStochasticMomentumTradingStrategy(Strategy):
    """Trade Stochastic K/D zone crossovers with fixed percentage exits.

    The FMZ source uses one five-minute bar stream despite its published title.
    Entry brackets are fixed from the signal bar close and remain active until
    an exit or a reversing signal completes the position lifecycle.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. A reversing signal closes the open position reduce-only
    first and defers the new entry (and its bracket) until ``on_position_closed`` proves
    the account flat with no pending orders. A bracket stop-loss or take-profit breach
    latches the exit (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; no entry is taken on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, close-then-open reversal
    and exit latch.
    """

    def __init__(
        self,
        config: DualTimeframeStochasticMomentumTradingStrategyConfig,
    ) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._stoch = Stochastics(
            int(config.stoch_period),
            int(config.stoch_d_period),
            int(config.stoch_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._prev_k: float | None = None
        self._prev_d: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        cross_up, cross_down, k = self._advance(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if not self._stoch.initialized:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._exit_pending:
            if self._latch_exit(is_long or is_short):
                return
            is_long = is_short = False
        if self._has_pending():
            return
        high = bar.high.as_double()
        low = bar.low.as_double()

        if (is_long and (low <= self._stop_price or high >= self._take_profit_price)) or (
            is_short and (high >= self._stop_price or low <= self._take_profit_price)
        ):
            self._clear_bracket()
            self._latch_exit(True)
            return

        long_signal, short_signal = self.entry_signals(
            cross_up=cross_up,
            cross_down=cross_down,
            k=k,
            oversold_level=float(self.config.oversold_level),
            overbought_level=float(self.config.overbought_level),
        )
        close = bar.close.as_double()
        if long_signal and not is_long:
            side = OrderSide.BUY
        elif short_signal and not is_short:
            side = OrderSide.SELL
        else:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._open(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._open(side, price)

    def _open(self, side: OrderSide, close: float) -> None:
        self._set_bracket(close, is_long=side == OrderSide.BUY)
        self._enter(side, close)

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

    @staticmethod
    def entry_signals(
        *,
        cross_up: bool,
        cross_down: bool,
        k: float,
        oversold_level: float,
        overbought_level: float,
    ) -> tuple[bool, bool]:
        """Return the source-equivalent long and short entry decisions."""
        return (
            cross_up and k < oversold_level,
            cross_down and k > overbought_level,
        )

    def _advance(self, bar: Bar) -> tuple[bool, bool, float]:
        previous_k = self._stoch.value_k if self._stoch.initialized else None
        previous_d = self._stoch.value_d if self._stoch.initialized else None
        self._stoch.update_raw(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )
        if previous_k is None or previous_d is None or not self._stoch.initialized:
            return False, False, 0.0
        self._prev_k = previous_k
        self._prev_d = previous_d
        k = self._stoch.value_k
        d = self._stoch.value_d
        return previous_k <= previous_d and k > d, previous_k >= previous_d and k < d, k

    def _set_bracket(self, price: float, *, is_long: bool) -> None:
        take_profit = float(self.config.take_profit_pct) / 100.0
        stop_loss = float(self.config.stop_loss_pct) / 100.0
        if is_long:
            self._take_profit_price = price * (1.0 + take_profit)
            self._stop_price = price * (1.0 - stop_loss)
        else:
            self._take_profit_price = price * (1.0 - take_profit)
            self._stop_price = price * (1.0 + stop_loss)

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._clear_bracket()
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._prev_k = None
        self._prev_d = None
        self._exit_pending = False
        self._deferred_entry = None
        self._clear_bracket()
