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


class BigBarReversalFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    period: PositiveInt = 10
    big_size_mult: PositiveFloat = 2.0
    body_size_threshold: PositiveFloat = 0.5
    use_bracket: bool = False
    sl_mult: PositiveFloat = 1.0
    tp_mult: PositiveFloat = 1.0
    reverse_trades: bool = False
    max_total_exposure_fraction: PositiveFloat = 0.30
    warmup_days: PositiveInt = 30


class BigBarReversalFlip(Strategy):
    """Contrarian big-bar reversal flip (bullish bar short, bearish bar long).

    FMZ index 4347 (Big-Surge-Big-Fall-Strategy.md). Pine default ``SLon=false`` — pure
    signal flip without brackets; optional bar-range TP/SL when ``use_bracket`` is enabled.
  ``bigbar = range >= avg_range * mult and body > range * body_size_threshold``;
    long on bearish big bar, short on bullish. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BigBarReversalFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ranges: deque[float] = deque(maxlen=int(config.period))
        self._tp: float | None = None
        self._sl: float | None = None
        self._signal_range: float | None = None
        self._pending_reversal: tuple[OrderSide, float | None] | None = None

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
        if self._has_pending():
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._pending_reversal is not None:
            if not self.portfolio.is_flat(self.config.instrument_id):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            side, signal_range = self._pending_reversal
            self._pending_reversal = None
            self._signal_range = signal_range
            self._enter(side, close)
            self._set_bracket(close, side)
            return

        if signals is None:
            return

        if self.config.use_bracket and (is_long or is_short):
            if is_long and self._tp is not None and high >= self._tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return
            if is_long and self._sl is not None and low <= self._sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return
            if is_short and self._tp is not None and low <= self._tp:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return
            if is_short and self._sl is not None and high >= self._sl:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_bracket()
                return

        long_sig, short_sig = signals
        if long_sig:
            side = OrderSide.SELL if self.config.reverse_trades else OrderSide.BUY
        elif short_sig:
            side = OrderSide.BUY if self.config.reverse_trades else OrderSide.SELL
        else:
            return

        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        if (side == OrderSide.BUY and is_short) or (side == OrderSide.SELL and is_long):
            self.cancel_all_orders(self.config.instrument_id)
            self._pending_reversal = (side, self._signal_range)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)
        self._set_bracket(close, side)

    def _set_bracket(self, entry: float, side: OrderSide) -> None:
        if not self.config.use_bracket or self._signal_range is None:
            self._clear_bracket()
            return
        dist = self._signal_range * float(self.config.sl_mult)
        tp_dist = self._signal_range * float(self.config.tp_mult)
        if side == OrderSide.BUY:
            self._sl = entry - dist
            self._tp = entry + tp_dist
        else:
            self._sl = entry + dist
            self._tp = entry - tp_dist

    def _clear_bracket(self) -> None:
        self._tp = None
        self._sl = None
        self._signal_range = None

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        bar_range = high - low
        body = (close - open_px) if close > open_px else (open_px - close)
        self._ranges.append(bar_range)
        if len(self._ranges) < int(self.config.period):
            return None
        avg_range = sum(self._ranges) / len(self._ranges)
        big = bar_range >= avg_range * float(self.config.big_size_mult)
        big = big and body > bar_range * float(self.config.body_size_threshold)
        long_cond = close < open_px and big
        short_cond = close > open_px and big
        if trade and big:
            self._signal_range = bar_range
        if not trade:
            return None
        return long_cond, short_cond

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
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
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="big-bar-reversal-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="big-bar-reversal-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ranges.clear()
        self._clear_bracket()
        self._pending_reversal = None
