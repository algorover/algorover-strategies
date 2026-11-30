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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbVwmaBreakoutPctBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 280
    bb_mult: PositiveFloat = 2.7
    take_profit_pct: PositiveFloat = 14.0
    stop_loss_pct: PositiveFloat = 6.0
    use_tp_sl_exit: bool = True
    warmup_days: PositiveInt = 90


class BbVwmaBreakoutPctBracketFlip(Strategy):
    """VWMA Bollinger ohlc4 breakout flip with pct brackets and breakdown exit.

    FMZ index 4019 (Multi-Timeframe-Bollinger-Momentum-Breakout-Strategy-with-Hull-Moving-Average.md).
  Executable Pine: long on ``crossover(ohlc4, upper)``, short on ``crossunder(ohlc4, lower)``
    with VWMA basis and stdev bands (280, 2.7); entry brackets 14% TP / 6% SL; default
    ``useTPSL`` closes long on ``crossunder(ohlc4, upper)``. MTF WMA/HMA filters are plot-only.
    Source title ``1H`` → ``1-HOUR-LAST-EXTERNAL`` (backtest header ``1d`` overridden by name).
    Source ``180`` (3h) HMA in security is display-only. ``notional_fraction`` replaces equity qty.
    """

    def __init__(self, config: BbVwmaBreakoutPctBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._volumes: deque[float] = deque(maxlen=bb_len + 2)
        self._prev_ohlc4: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._entry_price = 0.0
        self._tp_price = 0.0
        self._stop_price = 0.0
        self._side: str = "flat"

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

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_brackets_from_position(long=is_long)
            if self._bracket_hit(high=high, low=low, long=is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_long = is_short = False
            elif self.config.use_tp_sl_exit and signals["breakdown"] and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_brackets()
                is_long = False

        if self._has_pending():
            return

        if signals["breakout"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("long", close)
        elif signals["downbreak"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._open("short", close)

    def _vwma_bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        closes = list(self._closes)[-bb_len:]
        volumes = list(self._volumes)[-bb_len:]
        vol_sum = sum(volumes)
        basis = sum(c * v for c, v in zip(closes, volumes)) / (vol_sum if vol_sum > 0 else bb_len)
        dev = sqrt(sum((c - basis) ** 2 for c in closes) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        o = bar.open.as_double()
        h = bar.high.as_double()
        l = bar.low.as_double()
        c = bar.close.as_double()
        ohlc4 = (o + h + l + c) / 4.0
        prev_ohlc4 = self._prev_ohlc4
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        self._closes.append(c)
        self._volumes.append(bar.volume.as_double())
        bands = self._vwma_bands()
        if bands is None or prev_ohlc4 is None or prev_upper is None or prev_lower is None:
            if bands is not None:
                _, upper, lower = bands
                self._prev_ohlc4 = ohlc4
                self._prev_upper = upper
                self._prev_lower = lower
            return None
        _, upper, lower = bands
        breakout = crossed_over(prev_ohlc4, prev_upper, ohlc4, upper)
        downbreak = crossed_under(prev_ohlc4, prev_lower, ohlc4, lower)
        breakdown = crossed_under(prev_ohlc4, prev_upper, ohlc4, upper)
        self._prev_ohlc4 = ohlc4
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return {"breakout": breakout, "downbreak": downbreak, "breakdown": breakdown}

    def _open(self, side: str, price: float) -> None:
        tp_pct = float(self.config.take_profit_pct) / 100.0
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        if side == "long":
            self._tp_price = price * (1.0 + tp_pct)
            self._stop_price = price * (1.0 - sl_pct)
            self._enter(OrderSide.BUY, price)
        else:
            self._tp_price = price * (1.0 - tp_pct)
            self._stop_price = price * (1.0 + sl_pct)
            self._enter(OrderSide.SELL, price)
        self._side = side

    def _bracket_hit(self, *, high: float, low: float, long: bool) -> bool:
        if self._side == "flat":
            return False
        if long:
            return low <= self._stop_price or high >= self._tp_price
        return high >= self._stop_price or low <= self._tp_price

    def _reset_brackets(self) -> None:
        self._entry_price = 0.0
        self._side = "flat"
        self._tp_price = 0.0
        self._stop_price = 0.0

    def _refresh_brackets_from_position(self, *, long: bool) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return
        entry = float(positions[0].avg_px_open)
        self._entry_price = entry
        tp_pct = float(self.config.take_profit_pct) / 100.0
        sl_pct = float(self.config.stop_loss_pct) / 100.0
        self._side = "long" if long else "short"
        if long:
            self._tp_price = entry * (1.0 + tp_pct)
            self._stop_price = entry * (1.0 - sl_pct)
        else:
            self._tp_price = entry * (1.0 - tp_pct)
            self._stop_price = entry * (1.0 + sl_pct)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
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
                strategy_slug="bb-vwma-breakout-pct-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-vwma-breakout-pct-bracket-flip",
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
        self._volumes.clear()
        self._prev_ohlc4 = None
        self._prev_upper = None
        self._prev_lower = None
        self._reset_brackets()
