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


class BbWickReclaimDualEntryFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 51
    bb_mult: PositiveFloat = 1.1
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90


class BbWickReclaimDualEntryFlip(Strategy):
    """BB wick-touch entries plus close-reclaim entries with ID-scoped exits.

    FMZ index 4486 (布林带突破交易策略Bollinger-Bands-Breakout-Trading-Strategy.md).
    Pine order on each bar: ``high > upper`` opens ``Buy``; ``strategy.close("Buy")``
    only when ``low < upper`` on the ``Buy`` id (not ``Long``); ``low < lower`` opens
    ``Sell``; ``strategy.close("Sell")`` only when ``high > lower`` on the ``Sell`` id.
    Separately, close reclaiming inside
    the bands (``close[1] > upper[1] and close < upper and close > basis``) opens
    ``Long`` with an SMA stop while ``close >= basis``; the symmetric reclaim opens
    ``Short``. Netting port tracks which Pine entry id is active so ``close("Buy")``
    does not flatten a ``Long`` reclaim. Date ``window()`` is hardcoded true in
    source. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbWickReclaimDualEntryFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_kind: str | None = None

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
        bands = self._advance(bar, trade=True)
        if bands is None:
            return

        basis, upper, lower = bands
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        long_reclaim = (
            self._prev_close is not None
            and self._prev_upper is not None
            and self._prev_close > self._prev_upper
            and close < upper
            and close > basis
        )
        short_reclaim = (
            self._prev_close is not None
            and self._prev_lower is not None
            and self._prev_close < self._prev_lower
            and close > lower
            and close < basis
        )

        if self.portfolio.is_net_long(self.config.instrument_id):
            pos = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            pos = -1
        else:
            pos = 0
        kind = self._entry_kind if pos != 0 else None

        if high > upper:
            pos = 1
            kind = "buy"
        if low < upper and kind == "buy":
            pos = 0
            kind = None
        if low < lower:
            pos = -1
            kind = "sell"
        if high > lower and kind == "sell":
            pos = 0
            kind = None
        if long_reclaim:
            pos = 1
            kind = "long"
        if short_reclaim:
            pos = -1
            kind = "short"
        if kind == "long" and close >= basis and low <= basis:
            pos = 0
            kind = None
        if kind == "short" and close <= basis and high >= basis:
            pos = 0
            kind = None

        if pos > 0 and not self.config.allow_long:
            pos = 0
            kind = None
        if pos < 0 and not self.config.allow_short:
            pos = 0
            kind = None

        current = 0
        if self.portfolio.is_net_long(self.config.instrument_id):
            current = 1
        elif self.portfolio.is_net_short(self.config.instrument_id):
            current = -1

        if pos == current:
            self._entry_kind = kind if pos != 0 else None
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
            return

        if pos == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_kind = None
        elif not self._has_pending():
            if current != 0 and current != pos:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY if pos > 0 else OrderSide.SELL, close)
            self._entry_kind = kind
        elif current != 0 and pos == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._entry_kind = None

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(close)
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            self._prev_close = close
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        if not trade:
            self._prev_close = close
            self._prev_upper = upper
            self._prev_lower = lower
            return None
        self._prev_close = prev_close
        self._prev_upper = prev_upper
        self._prev_lower = prev_lower
        return basis, upper, lower

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
                strategy_slug="bb-wick-reclaim-dual-entry-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-wick-reclaim-dual-entry-flip",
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
        self._prev_upper = None
        self._prev_lower = None
        self._entry_kind = None
