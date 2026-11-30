from __future__ import annotations

from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "stoch-dual-ema-trend"


class StochDualEmaTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Stochastic extreme crosses filtered by a dual-EMA trend."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_ema_period: PositiveInt = 55
    slow_ema_period: PositiveInt = 89
    period_k: PositiveInt = 14
    period_d: PositiveInt = 3
    slowing: PositiveInt = 6
    oversold: PositiveFloat = 20.0
    overbought: PositiveFloat = 80.0
    take_profit_pct: float = 8.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class StochDualEmaTrend(Strategy):
    """Port of the FMZ stochastic and EMA trend-following Pine strategy.

    EMA(55/89), SMA-smoothed stochastic entries, trend-mismatch exits and
    level exits follow the Pine source. Percent risk levels are deliberately
    anchored to average entry price instead of Pine's moving ``close*pct``
    point-distance quirk. Take-profit 0 disables it.

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    stop could be disabled (preset 0); ``stop_loss_pct`` is now a required positive loss
    exit from the actual average entry, checked on completed bar low/high, that cancels
    open orders and latches reduce-only closes until flat with nothing pending.
    """

    def __init__(self, config: StochDualEmaTrendConfig) -> None:
        super().__init__(config)
        if config.fast_ema_period >= config.slow_ema_period:
            raise ValueError("fast_ema_period must be less than slow_ema_period")
        if config.take_profit_pct < 0.0:
            raise ValueError("take_profit_pct must be non-negative")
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
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.stoch = Stochastics(
            config.period_k,
            config.period_d,
            config.slowing,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._update(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prev_k = self.stoch.value_k if self.stoch.initialized else None
        prev_d = self.stoch.value_d if self.stoch.initialized else None
        self._update(bar)
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        if (
            prev_k is None
            or prev_d is None
            or not self.stoch.initialized
            or not self.fast_ema.initialized
            or not self.slow_ema.initialized
        ):
            return
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(bar, is_long=is_long)
        if self._exit_pending or stop_hit:
            self._entry_price = 0.0
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return

        k, d = self.stoch.value_k, self.stoch.value_d
        diff = self.fast_ema.value - self.slow_ema.value
        stoch_long = (
            prev_k <= prev_d
            and k > d
            and k < float(self.config.oversold)
        )
        stoch_short = (
            prev_k >= prev_d
            and k < d
            and k > float(self.config.overbought)
        )
        long_level_exit = prev_k <= float(self.config.overbought) < k
        short_level_exit = prev_k >= float(self.config.oversold) > k
        close = bar.close.as_double()

        side = None
        if stoch_long and diff >= 0.0 and self.config.allow_long and not is_long:
            side = OrderSide.BUY
        elif stoch_short and diff < 0.0 and self.config.allow_short and not is_short:
            side = OrderSide.SELL
        if side is not None:
            if in_position:
                # Close reduce-only first; the new side opens only once actually flat.
                self._deferred_entry = (side, close)
                self.close_all_positions(iid, reduce_only=True)
            else:
                self._enter(side, close)
            return

        if in_position:
            entry = self._average_entry() or self._entry_price
            target_ratio = self.config.take_profit_pct / 100.0
            if is_long:
                signal_exit = (stoch_long and diff < 0.0) or long_level_exit
                target_hit = (
                    target_ratio > 0.0
                    and bar.high.as_double() >= entry * (1.0 + target_ratio)
                )
            else:
                signal_exit = (stoch_short and diff >= 0.0) or short_level_exit
                target_hit = (
                    target_ratio > 0.0
                    and bar.low.as_double() <= entry * (1.0 - target_ratio)
                )
            if signal_exit or target_hit:
                self.close_all_positions(iid, reduce_only=True)
                self._entry_price = 0.0

    def _update(self, bar: Bar) -> None:
        close = bar.close.as_double()
        self.fast_ema.update_raw(close)
        self.slow_ema.update_raw(close)
        self.stoch.update_raw(bar.high.as_double(), bar.low.as_double(), close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _fill_price(self) -> float | None:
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
        entry = self._fill_price()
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
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            )
        )
        self._entry_price = price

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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.stoch.reset()
        self._entry_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
