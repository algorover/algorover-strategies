from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.config import NonNegativeInt, PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def is_buy_signal(ratio: float, target: float, *, buy_high_volatility: bool) -> bool:
    """Return the FMZ entry condition for the selected volatility mode."""
    return ratio > target if buy_high_volatility else ratio < target


def should_close(holding_bars: int, sell_after_n_bars_length: int) -> bool:
    """Match the source's strict greater-than timed-exit condition."""
    return holding_bars > sell_after_n_bars_length


class BuyLowOrHighVolatilityConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    buy_high_volatility: bool = False
    volatility_target_ratio: PositiveFloat = 1.0
    atr_length: PositiveInt = 14
    sell_after_n_bars_length: NonNegativeInt = 5
    order_quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 90


class BuyLowOrHighVolatility(Strategy):
    """Buy low or high normalized ATR regimes and exit with a timed limit order.

    The source uses daily bars, Wilder ATR normalized by close, and an SMA whose
    length is five times the ATR length. A position is held until the counter is
    strictly greater than the configured number of bars. The exit is a reduce-only
    limit order at the signal bar close, matching the Pine ``strategy.exit`` call.
    """

    def __init__(self, config: BuyLowOrHighVolatilityConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._average_normalized_atr = SimpleMovingAverage(int(config.atr_length) * 5)
        self._holding_bars = 0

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
            self._update_ratio(data)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        ratio = self._update_ratio(bar)
        if ratio is None:
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long:
            self._holding_bars += 1
            if should_close(self._holding_bars, int(self.config.sell_after_n_bars_length)):
                if not self._has_pending_orders():
                    self._submit_timed_exit(bar)
                self._holding_bars = 0
            return

        self._holding_bars = 0
        if self._has_pending_orders():
            return
        if is_buy_signal(
            ratio,
            float(self.config.volatility_target_ratio),
            buy_high_volatility=bool(self.config.buy_high_volatility),
        ):
            self._submit_entry()

    def _update_ratio(self, bar: Bar) -> float | None:
        """Update both indicators and return ATR divided by its moving average."""
        self._atr.handle_bar(bar)
        if not self._atr.initialized:
            return None

        close = bar.close.as_double()
        if close <= 0.0:
            return None
        normalized_atr = float(self._atr.value) / close
        self._average_normalized_atr.update_raw(normalized_atr)
        if not self._average_normalized_atr.initialized:
            return None

        average = float(self._average_normalized_atr.value)
        return normalized_atr / average if average > 0.0 else None

    def _submit_entry(self) -> None:
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _submit_timed_exit(self, bar: Bar) -> None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return
        position = positions[0]
        self.submit_order(
            self.order_factory.limit(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=position.quantity,
                price=bar.close,
                reduce_only=True,
            ),
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _managed_quantity(self, price: float):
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
                strategy_slug="buy-low-or-high-volatility", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="buy-low-or-high-volatility", instrument_id=str(self.config.instrument_id),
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
        self._atr.reset()
        self._average_normalized_atr.reset()
        self._holding_bars = 0

        return True
