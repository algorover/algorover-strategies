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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbUpperFadePctBracketLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 25
    bb_mult: PositiveFloat = 2.0
    risk_capital_pct: PositiveFloat = 1.0
    tp_factor: PositiveFloat = 2.0
    invert_buy_logic: bool = False
    cooldown_hours: PositiveInt = 6
    warmup_days: PositiveInt = 90


class BbUpperFadePctBracketLong(Strategy):
    """Long-only SMA BB fade of the upper band with percent SL/TP and a 6h cooldown.

    FMZ index 4505 (布林带跨度交易策略Bollinger-Band-Breakout-Trading-Strategy.md).
    Default ``invertBuyLogic=false``: long on ``crossunder(close, upper)``. Inverted
    mode uses ``crossover(close, lower)``. No short ``strategy.entry``. Stop is
    ``avg * (1 - risk_pct/100)``; take profit when ``close > avg * (1 + risk_pct/100
    * tp_factor)``. After any position-size change, new entries are blocked for
    ``cooldown_hours`` (Pine ``6h`` from ``lastSellHour + 6 hours``, not the
    narrative 24h). Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Pine cash
    qty/leverage sizing replaced by managed ``order_fraction``.
    """

    def __init__(self, config: BbUpperFadePctBracketLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._last_change_ns = 0
        self._was_flat = True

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
        buy_signal, close = self._advance(bar, trade=True)
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        if is_long != (not self._was_flat):
            self._last_change_ns = int(bar.ts_event)
        self._was_flat = not is_long

        if is_long:
            if self._bracket_hit(high=high, low=low, close=close):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_price = 0.0
                self._last_change_ns = int(bar.ts_event)
                self._was_flat = True
                return

        if self._has_pending():
            return
        if not buy_signal:
            return
        cooldown_ns = int(self.config.cooldown_hours) * 3_600_000_000_000
        if self._last_change_ns > 0 and int(bar.ts_event) <= self._last_change_ns + cooldown_ns:
            return
        if is_long:
            return
        self._enter(OrderSide.BUY, close)
        self._entry_price = close
        self._last_change_ns = int(bar.ts_event)
        self._was_flat = False

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, float]:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            self._prev_close = close
            return False, close
        _, upper, lower = bands
        buy = False
        if prev_close is not None and prev_upper is not None and prev_lower is not None:
            fade_upper = _crossed_under(prev_close, prev_upper, close, upper)
            bounce_lower = _crossed_over(prev_close, prev_lower, close, lower)
            buy = bounce_lower if self.config.invert_buy_logic else fade_upper
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return False, close
        return buy, close

    def _bracket_hit(self, *, high: float, low: float, close: float) -> bool:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if positions:
            self._entry_price = float(positions[0].avg_px_open)
        entry = self._entry_price
        if entry <= 0.0:
            return False
        risk = float(self.config.risk_capital_pct) / 100.0
        sl_factor = 1.0 - risk
        tp_factor = 1.0 + risk * float(self.config.tp_factor)
        # Pine: strategy.exit stop uses stop price; strategy.close when=close for TP.
        return low <= entry * sl_factor or close > entry * tp_factor

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="bb-upper-fade-pct-bracket-long",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-upper-fade-pct-bracket-long",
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
        self._entry_price = 0.0
        self._last_change_ns = 0
        self._was_flat = True
