from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import ceil

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot

from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def chande_momentum(close: float, prev_close: float, m1_window: deque[float], m2_window: deque[float]) -> float | None:
    change = close - prev_close
    m1_window.append(max(change, 0.0))
    m2_window.append(max(-change, 0.0))
    if len(m1_window) < m1_window.maxlen:
        return None
    sm1 = sum(m1_window)
    sm2 = sum(m2_window)
    denom = sm1 + sm2
    if denom == 0.0:
        return 0.0
    return 100.0 * (sm1 - sm2) / denom


def percentile_nearest_rank(values: tuple[float, ...], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int(ceil(percentile / 100.0 * len(ordered)))
    rank = max(1, min(rank, len(ordered)))
    return ordered[rank - 1]


class ChandePercentileExtremeFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    chande_length: PositiveInt = 9
    lookback_length: PositiveInt = 425
    buy_percentile: float = 1.0
    sell_percentile: float = 99.0
    order_fraction: PositiveFloat = 0.30
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class ChandePercentileExtremeFlip(Strategy):
    """Chande momentum percentile extreme entry flip.

    FMZ index 4775 (极端分布摆动策略Extreme-Distribution-Swing-Strategy.md).
    Executable Pine: long when ``chandeMO < percentile_nearest_rank(..., 1)``;
    short when ``chandeMO > percentile_nearest_rank(..., 99)``; commented exits omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. ``notional_fraction`` replaces sizing.

    Changelog 2026-08-20: initial port; exit percentile legs left commented in Pine.
    """

    def __init__(self, config: ChandePercentileExtremeFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        length = int(config.chande_length)
        lookback = int(config.lookback_length)
        self._m1: deque[float] = deque(maxlen=length)
        self._m2: deque[float] = deque(maxlen=length)
        self._chande_history: deque[float] = deque(maxlen=lookback)
        self._previous_close: float | None = None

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        if self._previous_close is None:
            self._previous_close = close
            return False, False

        chande = chande_momentum(close, self._previous_close, self._m1, self._m2)
        self._previous_close = close
        if chande is None:
            return False, False

        self._chande_history.append(chande)
        if len(self._chande_history) < self._chande_history.maxlen:
            return False, False

        window = tuple(self._chande_history)
        buy_level = percentile_nearest_rank(window, float(self.config.buy_percentile))
        sell_level = percentile_nearest_rank(window, float(self.config.sell_percentile))
        long_sig = chande < buy_level
        short_sig = chande > sell_level
        return (long_sig, short_sig) if trade else (False, False)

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

    def _qty(self, price: float, *, strategy_size_multiplier: float = 1.0):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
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
                strategy_size_multiplier=strategy_size_multiplier,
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
                strategy_slug="chande-percentile-extreme-flip", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="chande-percentile-extreme-flip", instrument_id=str(self.config.instrument_id),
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
        self._m1.clear()
        self._m2.clear()
        self._chande_history.clear()
        self._previous_close = None
