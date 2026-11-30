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
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "triple-standard-deviation-momentum-reversal"


class TripleStandardDeviationMomentumReversalStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configure the daily long-only standard-deviation reversal strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 20
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0186057
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0223


class TripleStandardDeviationMomentumReversalStrategy(Strategy):
    """Enter long on a lower-band crossover and exit on an upper-band crossunder.

    Managed runtime (Strategy Refactor V3): the single long entry is one
    ``capital_fraction_decision`` of ``order_fraction`` (legacy fixed 1 ETH) against the
    Runtime exposure snapshot. The source has no stop, so a ``stop_loss_pct`` loss exit from
    the actual average fill is checked on completed bars. The band exit and the stop close
    through a persistent exit latch (cancel orders, reduce-only close until flat with nothing
    pending); a long without an average price is latch-closed.
    """

    def __init__(self, config: TripleStandardDeviationMomentumReversalStrategyConfig) -> None:
        super().__init__(config)
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        # Registered indicators are updated before historical and live bar callbacks.
        self.register_indicator_for_bars(self.config.bar_type, self.bollinger)
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._remember_ready_values(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        close = bar.close.as_double()
        previous = self._previous_values()
        self._remember_ready_values(close)
        if self._exit_pending and self._latch_exit():
            return
        if self._stop_hit(bar):
            self._latch_exit()
            return
        if previous is None or not self.bollinger.initialized:
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        previous_close, previous_upper, previous_lower = previous
        enter_long, exit_long = self._signals(
            previous_close=previous_close,
            close=close,
            previous_upper=previous_upper,
            upper=self.bollinger.upper,
            previous_lower=previous_lower,
            lower=self.bollinger.lower,
        )
        if exit_long and self.portfolio.is_net_long(self.config.instrument_id):
            self._latch_exit()
            return

        if enter_long and not self.portfolio.is_net_long(self.config.instrument_id):
            self._enter_long(close)

    def _stop_hit(self, bar: Bar) -> bool:
        """Return True when the completed bar breached the stop from the actual average."""
        if not self.portfolio.is_net_long(self.config.instrument_id):
            return False
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        average = float(positions[0].avg_px_open) if positions else 0.0
        if average <= 0.0:
            return True  # untracked position: fail closed
        pct = float(self.config.stop_loss_pct)
        return bar.low.as_double() * 100.0 <= average * (100.0 - pct)

    def _latch_exit(self) -> bool:
        """Cancel orders and keep closing reduce-only until flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _remember_ready_values(self, close: float) -> None:
        """Retain the current close and initialized bands for the next crossover."""
        if not self.bollinger.initialized:
            return
        self._previous_close = close
        self._previous_upper = self.bollinger.upper
        self._previous_lower = self.bollinger.lower

    def _previous_values(self) -> tuple[float, float, float] | None:
        """Return the prior close, upper band, and lower band when all are ready."""
        values = (self._previous_close, self._previous_upper, self._previous_lower)
        if any(value is None for value in values):
            return None
        return values  # type: ignore[return-value]

    @staticmethod
    def _crossed_above(
        previous_value: float,
        previous_reference: float,
        value: float,
        reference: float,
    ) -> bool:
        """Match Pine crossover with equality allowed only on the prior bar."""
        return value > reference and previous_value <= previous_reference

    @staticmethod
    def _crossed_below(
        previous_value: float,
        previous_reference: float,
        value: float,
        reference: float,
    ) -> bool:
        """Match Pine crossunder with equality allowed only on the prior bar."""
        return value < reference and previous_value >= previous_reference

    @classmethod
    def _signals(
        cls,
        *,
        previous_close: float,
        close: float,
        previous_upper: float,
        upper: float,
        previous_lower: float,
        lower: float,
    ) -> tuple[bool, bool]:
        """Return the source entry and exit signals as an ordered boolean pair."""
        enter_long = cls._crossed_above(previous_close, previous_lower, close, lower)
        exit_long = cls._crossed_below(previous_close, previous_upper, close, upper)
        return enter_long, exit_long

    def _enter_long(self, price: float) -> None:
        """Submit one market buy while preserving Pine's zero-pyramiding behavior."""
        assert self.instrument is not None
        if self._has_pending_orders():
            return
        quantity = self._qty(price)
        if quantity is None:
            return

        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _qty(self, price: float):
        """Size one opening order from the Runtime exposure snapshot."""
        assert self.instrument is not None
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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._exit_pending = False
