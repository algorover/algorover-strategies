from __future__ import annotations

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

STRATEGY_SLUG = "ema30-close-cross-bracket-long"


class Ema30CloseCrossBracketLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_period: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.03
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class Ema30CloseCrossBracketLong(Strategy):
    """EMA close crossover long-only with percent bracket exits.

    FMZ index 3683 (基于间隔交易策略Spaced-Out-Trading-Strategy.md).
    Pine: ``crossover(close, ema30)`` opens long when flat;
    ``crossunder(close, ema30)`` closes; ``strategy.exit`` posts 2% stop and 3%
    take-profit from entry. Long-only (no short leg). Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract (V3): one long position; the opening is sized by the
    shared capital-fraction decision against the Runtime exposure snapshot and the
    bracket is fixed from the signal close only when the order is submitted (or
    rebuilt from the actual average fill when unknown). A bracket hit cancels orders
    and latches reduce-only closes until actually flat with no pending orders.
    """

    def __init__(self, config: Ema30CloseCrossBracketLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.0001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a fraction and must be in [0.0001, 1)")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            self._advance(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        enter_long, exit_long = self._advance(close)

        if is_long and self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            self._rebuild_brackets()
        if self._exit_pending or (is_long and self._bracket_hit(high=high, low=low)):
            self._clear_brackets()
            self._latch_exit()
            return
        if self._has_pending():
            return

        if enter_long and not is_long:
            if self._enter(OrderSide.BUY, close):
                sl_pct = float(self.config.stop_loss_pct)
                tp_pct = float(self.config.take_profit_pct)
                self._stop_price = close * (1.0 - sl_pct)
                self._take_profit_price = close * (1.0 + tp_pct)
        elif exit_long and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_brackets()

    def _advance(self, close: float) -> tuple[bool, bool]:
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._ema.update_raw(close)
        enter_long = exit_long = False
        if self._ema.initialized:
            ema_val = float(self._ema.value)
            if prev_close is not None and prev_ema is not None:
                enter_long = prev_close <= prev_ema and close > ema_val
                exit_long = prev_close >= prev_ema and close < ema_val
            self._prev_ema = ema_val
        self._prev_close = close
        return enter_long, exit_long

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 and self._take_profit_price <= 0.0:
            return False
        if self._stop_price > 0.0 and low <= self._stop_price:
            return True
        return self._take_profit_price > 0.0 and high >= self._take_profit_price

    def _rebuild_brackets(self) -> None:
        """Recreate an unknown bracket from the actual average fill price."""
        for position in self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        ):
            average = float(position.avg_px_open)
            if average > 0.0:
                self._stop_price = average * (1.0 - float(self.config.stop_loss_pct))
                self._take_profit_price = average * (1.0 + float(self.config.take_profit_pct))
                return

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _latch_exit(self) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _qty(self, price: float):
        """Size an opening from the Runtime snapshot; never assume zero exposure."""
        instrument = self.instrument
        assert instrument is not None
        config = self.config
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [config.instrument_id], fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=config.initial_capital,
                leverage=config.leverage,
                order_fraction=config.order_fraction,
                max_total_exposure_fraction=config.max_total_exposure_fraction,
                max_equivalent_leverage=config.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(instrument.multiplier),
                min_quantity=(
                    float(instrument.min_quantity) if instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(instrument.min_notional) if instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(config.instrument_id),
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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._prev_close = None
        self._prev_ema = None
        self._clear_brackets()
        self._exit_pending = False
