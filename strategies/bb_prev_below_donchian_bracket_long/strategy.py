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


class BbPrevBelowDonchianBracketLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    bracket_length: PositiveInt = 10
    warmup_days: PositiveInt = 90


class BbPrevBelowDonchianBracketLong(Strategy):
    """Long after a fully-below-lower bar, with rolling 10-bar high/low brackets.

    FMZ index 4493 (布林带突破股票策略Bollinger-Breakout-Stock-Strategy.md).
    Pine: ``if open[1] < lwr[1] and close[1] < lwr[1]`` then
    ``strategy.entry("bb_buy", long=true)`` and ``strategy.exit`` with
    ``stop=lowest(10)`` / ``limit=highest(10)``. Comment claims a current-bar
    reclaim; executable code does not check the current close vs the lower band.
    Short ``strategy.entry`` / ``exit`` are commented out — long-only. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.     Brackets refresh on every signal bar.
    Managed ``order_fraction`` replaces the Pine default quantity.
    Changelog 2026-08-19: review — bracket hits use bar low/high before refresh/entry.
    """

    def __init__(self, config: BbPrevBelowDonchianBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._highs: deque[float] = deque(maxlen=int(config.bracket_length))
        self._lows: deque[float] = deque(maxlen=int(config.bracket_length))
        self._prev_open: float | None = None
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, stop_level, profit_level = signals
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)

        if is_long:
            hit_stop = self._stop_price > 0.0 and low <= self._stop_price
            hit_tp = self._take_profit_price > 0.0 and high >= self._take_profit_price
            if hit_stop or hit_tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._stop_price = 0.0
                self._take_profit_price = 0.0
                is_long = False

        if long_sig:
            self._stop_price = stop_level
            self._take_profit_price = profit_level
            if not is_long and not self._has_pending():
                self._enter(close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, float, float] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_open = self._prev_open
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        self._closes.append(close)
        self._highs.append(high)
        self._lows.append(low)
        length = int(self.config.bb_length)
        if len(self._closes) < length or len(self._highs) < int(self.config.bracket_length):
            if len(self._closes) >= length:
                window = list(self._closes)
                basis = sum(window) / length
                dev = float(self.config.bb_mult) * sqrt(
                    sum((x - basis) ** 2 for x in window) / length
                )
                self._prev_lower = basis - dev
            self._prev_open = open_
            self._prev_close = close
            return False, 0.0, 0.0
        window = list(self._closes)
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        lower = basis - dev
        long_sig = (
            prev_open is not None
            and prev_close is not None
            and prev_lower is not None
            and prev_open < prev_lower
            and prev_close < prev_lower
        )
        stop_level = min(self._lows)
        profit_level = max(self._highs)
        self._prev_open = open_
        self._prev_close = close
        self._prev_lower = lower
        if not trade:
            return False, 0.0, 0.0
        return long_sig, stop_level, profit_level

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float):
        """Size an opening order through the shared V3 exposure contract.

        The snapshot includes current equity, filled gross exposure, and reserved
        opening-order exposure. Exits are submitted separately from the actual
        position and never pass through this entry-sizing path.
        """
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-prev-below-donchian-bracket-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-prev-below-donchian-bracket-long",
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
        self._highs.clear()
        self._lows.clear()
        self._prev_open = None
        self._prev_close = None
        self._prev_lower = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
