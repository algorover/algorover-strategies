from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, Stochastics
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-cross-bidirectional-bracket"


class StochCrossBidirectionalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_period: PositiveInt = 2
    stoch_k_smoothing: PositiveInt = 1
    stoch_d_period: PositiveInt = 1
    oversold_level: PositiveFloat = 20.0
    overbought_level: PositiveFloat = 80.0
    take_profit_pct: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 1.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochCrossBidirectionalBracket(Strategy):
    """Stochastic crossover entries with percent brackets and signal exits.

    FMZ index 3694 (Bidirectional-Stop-Loss-Take-Profit-Strategy-Based-on-Stochastic-Crossover.md).
  Long on ``crossover(k,d)`` with ``k < 20``; short on ``crossunder`` with ``k > 80``.
    Pine tick brackets ``loss=600`` / ``profit=1200`` converted to ``stop_loss_pct`` /
    ``take_profit_pct`` preserving 1:2 R:R. Signal exits: crossunder with ``k <= 80``
    closes long; crossover with ``k >= 20`` closes short. Source ``period: 10m`` →
    ``1-HOUR-LAST-EXTERNAL`` (Binance no 10m); stoch lengths rescaled 14/3/3 → 2/1/1.

    Changelog 2026-08-17: initial port; 10m→1h length rescale; tick TP/SL → percent.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal (including an entry signal on the bar a bracket or signal exit closes the
    position) closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The
    ``stop_loss_pct`` / ``take_profit_pct`` brackets are now anchored to the actual
    average entry (restart-safe) instead of the signal close; a stop breach cancels open
    orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: StochCrossBidirectionalBracketConfig) -> None:
        super().__init__(config)
        if config.oversold_level >= config.overbought_level:
            raise ValueError("oversold_level must be less than overbought_level")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct <= 99.99:
            raise ValueError("stop_loss_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self._stoch = Stochastics(
            int(config.stoch_period),
            int(config.stoch_d_period),
            int(config.stoch_k_smoothing),
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._prev_k: float | None = None
        self._prev_d: float | None = None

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
        signals = self._signals(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        iid = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None:
            return
        exiting = (
            (is_long and (signals["exit_long"] or self._take_profit_hit(bar, is_long=True)))
            or (is_short and (signals["exit_short"] or self._take_profit_hit(bar, is_long=False)))
        )
        side = None
        if signals["long"] and not is_long:
            side = OrderSide.BUY
        elif signals["short"] and not is_short:
            side = OrderSide.SELL
        if exiting or (side is not None and in_position):
            # Close reduce-only first; a new side opens only once actually flat.
            if side is not None and not self._has_pending():
                self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        if side is None or self._has_pending():
            return
        self._enter(side, close)

    def _signals(self, bar: Bar) -> dict[str, bool] | None:
        cross_up, cross_dn, k = self._advance(bar, trade=True)
        if self._prev_k is None or not self._stoch.initialized:
            return None
        oversold = float(self.config.oversold_level)
        overbought = float(self.config.overbought_level)
        return {"long": cross_up and k < oversold, "short": cross_dn and k > overbought,
                "exit_long": cross_dn and k <= overbought, "exit_short": cross_up and k >= oversold}

    def _take_profit_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent take-profit from the actual average fill on completed-bar high/low."""
        entry = self._entry_price()
        if entry is None:
            return False
        pct = float(self.config.take_profit_pct)
        if is_long:
            return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, float]:
        if self._stoch.initialized:
            self._prev_k = self._stoch.value_k
            self._prev_d = self._stoch.value_d
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._stoch.update_raw(high, low, close)
        if self._prev_k is None or self._prev_d is None or not self._stoch.initialized:
            return False, False, 0.0
        k, d = self._stoch.value_k, self._stoch.value_d
        cross_up = self._prev_k <= self._prev_d and k > d
        cross_dn = self._prev_k >= self._prev_d and k < d
        return cross_up, cross_dn, k

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _entry_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._entry_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return bar.low.as_double() * 100.0 <= entry * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= entry * (100.0 + pct)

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

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._stoch.reset()
        self._prev_k = self._prev_d = None
        self._exit_pending = False
        self._deferred_entry = None
