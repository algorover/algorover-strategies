from __future__ import annotations

from collections import deque
from datetime import timedelta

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


def _sma(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    return sum(window) / length


class BrokenHlFastMaExitFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_length: PositiveInt = 5
    slow_ma_length: PositiveInt = 10
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BrokenHlFastMaExitFlip(Strategy):
    """Prior-candle HL break with dual SMA filter and fast-MA cross exits.

    FMZ index 5464 (跟踪价格突破高低策略Broken-High-Low-Strategy.md). Long when
    bullish bar breaks above prior bearish open with ``fastMA > slowMA``; short
    when bearish bar breaks below prior bullish open with ``fastMA < slowMA``;
    exit long on ``ta.crossunder(close, fastMA)``, short on crossover. Pine
    ``strategy.entry("Short Entry", strategy.long)`` typo ported as short.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BrokenHlFastMaExitFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.slow_ma_length) + 2)
        self._opens: deque[float] = deque(maxlen=3)
        self._prev_close: float | None = None
        self._prev_fast_ma: float | None = None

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
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if self._loss_exit_hit(close, is_long=is_long, is_short=is_short):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if signals is None or self._has_pending():
            return

        if is_long and signals["long_close"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False
        elif is_short and signals["short_close"]:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        if signals["long_open"] and self.config.allow_long and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif signals["short_open"] and self.config.allow_short and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_px = bar.open.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._opens.append(open_px)
        fast_ma = _sma(self._closes, int(self.config.fast_ma_length))
        slow_ma = _sma(self._closes, int(self.config.slow_ma_length))
        if fast_ma is None or slow_ma is None or len(self._opens) < 2:
            self._prev_close = close
            self._prev_fast_ma = fast_ma
            return None

        prev_open = self._opens[-2]
        is_green = close > open_px
        is_red = close < open_px
        prior_green = len(self._opens) >= 2 and self._closes[-2] > prev_open
        prior_red = len(self._opens) >= 2 and self._closes[-2] < prev_open
        prior_red_broken = is_green and prior_red and close > prev_open
        prior_green_broken = is_red and prior_green and close < prev_open

        long_open = prior_red_broken and fast_ma > slow_ma
        short_open = prior_green_broken and fast_ma < slow_ma

        long_close = short_close = False
        prev_close = self._prev_close
        prev_fast = self._prev_fast_ma
        if prev_close is not None and prev_fast is not None:
            long_close = _crossed_under(prev_close, prev_fast, close, fast_ma)
            short_close = _crossed_over(prev_close, prev_fast, close, fast_ma)

        self._prev_close = close
        self._prev_fast_ma = fast_ma
        if not trade:
            return None
        return {
            "long_open": long_open,
            "short_open": short_open,
            "long_close": long_close,
            "short_close": short_close,
        }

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
        multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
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
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="broken-hl-fast-ma-exit-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="broken-hl-fast-ma-exit-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _loss_exit_hit(self, price: float, *, is_long: bool, is_short: bool) -> bool:
        entry_price = self._average_entry_price()
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and price <= entry_price * (1.0 - stop_fraction)) or (
            is_short and price >= entry_price * (1.0 + stop_fraction)
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._opens.clear()
        self._prev_close = None
        self._prev_fast_ma = None
