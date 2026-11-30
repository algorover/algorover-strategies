from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbSmaDipRipReclaimFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 45
    bb_mult: PositiveFloat = 1.25
    long_ma_period: PositiveInt = 900
    short_ma_period: PositiveInt = 60
    warmup_days: PositiveInt = 90


class BbSmaDipRipReclaimFlip(Strategy):
    """BB lower/upper reclaim with dual SMA trend filter and conditional flip.

    FMZ index 5404 (趋势跟踪买入低点卖出高点策略Trend-Following-Buy-Dip-Sell-Peak-Strategy.md).
    Long on close reclaim above lower band when long SMA below price and short SMA above;
    short on reclaim above upper with inverted MA stack; closes opposite leg when reclaim
    fires without entry conditions.     Source ``period: 3h`` → ``1-HOUR-LAST-EXTERNAL``
    (Binance no 3h); bar lengths scaled ×3 (3h/1h). Reclaim compares
    ``close[1]`` to the current bar's band (Pine ``source[1] < lower``), not
    the prior bar's band.
    """

    def __init__(self, config: BbSmaDipRipReclaimFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        hist = max(int(config.bb_length), int(config.long_ma_period), int(config.short_ma_period)) + 2
        self._closes: deque[float] = deque(maxlen=hist)
        self._prev_close: float | None = None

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
        state = self._advance(bar, trade=True)
        if state is None or self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if state["reclaim_lower"]:
            if state["long_ma"] < close and state["short_ma"] > close:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not self.portfolio.is_net_long(self.config.instrument_id):
                    self._enter(OrderSide.BUY, close)
            elif is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

        if state["reclaim_upper"]:
            if state["long_ma"] > close and state["short_ma"] < close:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                if not self.portfolio.is_net_short(self.config.instrument_id):
                    self._enter(OrderSide.SELL, close)
            elif is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _bands_and_mas(self) -> dict[str, float] | None:
        bb_len = int(self.config.bb_length)
        long_len = int(self.config.long_ma_period)
        short_len = int(self.config.short_ma_period)
        if len(self._closes) < max(bb_len, long_len, short_len):
            return None
        window = list(self._closes)
        bb_slice = window[-bb_len:]
        basis = sum(bb_slice) / bb_len
        dev = float(self.config.bb_mult) * sqrt(
            sum((v - basis) ** 2 for v in bb_slice) / bb_len,
        )
        long_ma = sum(window[-long_len:]) / long_len
        short_ma = sum(window[-short_len:]) / short_len
        return {
            "basis": basis,
            "upper": basis + dev,
            "lower": basis - dev,
            "long_ma": long_ma,
            "short_ma": short_ma,
        }

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        self._closes.append(close)
        metrics = self._bands_and_mas()
        if metrics is None:
            self._prev_close = close
            return None

        lower = metrics["lower"]
        upper = metrics["upper"]
        reclaim_lower = prev_close is not None and prev_close < lower and close > lower
        reclaim_upper = prev_close is not None and prev_close < upper and close > upper
        self._prev_close = close
        if not trade:
            return None
        return {
            **metrics,
            "reclaim_lower": reclaim_lower,
            "reclaim_upper": reclaim_upper,
        }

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

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-sma-dip-rip-reclaim-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-sma-dip-rip-reclaim-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_close = None
