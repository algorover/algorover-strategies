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


class BbSmaGoldenBandCrossFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 1
    bb_mult: PositiveFloat = 2.0
    ma1_length: PositiveInt = 2
    ma2_length: PositiveInt = 7
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30


class BbSmaGoldenBandCrossFlip(Strategy):
    """BB band crossover AND SMA golden/death cross — long/short flip.

    FMZ index 4476 (布林带和移动平均线组合策略Bollinger-Bands-and-Moving-Averages-
    Combination-Strategy.md). Pine: long when ``crossover(close, upper) and
    crossover(ma1, ma2)``; short when ``crossunder(close, lower) and
    crossunder(ma1, ma2)``; ``strategy.entry`` plus ``strategy.close`` of the
    opposite id on the same condition. Source ``period: 2m`` (Binance no 2m) →
    ``1-HOUR-LAST-EXTERNAL``; bar-count lengths rescaled ×2/60 (BB 20→1, MA 50→2,
    MA 200→7).
    """

    def __init__(self, config: BbSmaGoldenBandCrossFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        span = max(int(config.bb_length), int(config.ma1_length), int(config.ma2_length))
        self._closes: deque[float] = deque(maxlen=span)
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._prev_ma1: float | None = None
        self._prev_ma2: float | None = None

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
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        average_open_price = self._average_open_price()
        if is_long and average_open_price is not None:
            stop_price = average_open_price * (1.0 - float(self.config.stop_loss_pct) / 100.0)
            if bar.low.as_double() <= stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if is_short and average_open_price is not None:
            stop_price = average_open_price * (1.0 + float(self.config.stop_loss_pct) / 100.0)
            if bar.high.as_double() >= stop_price:
                self.close_all_positions(trade_id, reduce_only=True)
                return
        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                is_short = False
            if not is_long and not self._has_pending():
                self._enter(OrderSide.BUY, close)
        if short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                is_long = False
            if not is_short and not self._has_pending():
                self._enter(OrderSide.SELL, close)

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        prev_ma1 = self._prev_ma1
        prev_ma2 = self._prev_ma2

        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        ma1 = self._sma(int(self.config.ma1_length))
        ma2 = self._sma(int(self.config.ma2_length))
        if len(self._closes) < bb_len or ma1 is None or ma2 is None:
            return None

        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_ma1 = ma1
        self._prev_ma2 = ma2
        if (
            prev_close is None
            or prev_upper is None
            or prev_lower is None
            or prev_ma1 is None
            or prev_ma2 is None
        ):
            return None

        long_sig = _crossed_over(prev_close, prev_upper, close, upper) and _crossed_over(
            prev_ma1, prev_ma2, ma1, ma2
        )
        short_sig = _crossed_under(prev_close, prev_lower, close, lower) and _crossed_under(
            prev_ma1, prev_ma2, ma1, ma2
        )
        if not trade:
            return False, False
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        qty = self._qty(price)
        if qty is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        return True

    def _average_open_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        return float(positions[0].avg_px_open) if positions else None

    def _qty(self, price: float):
        assert self.instrument is not None
        try:
            current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(
                self,
                price,
            )
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage,
                ),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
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
                strategy_slug="bb-sma-golden-band-cross-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-sma-golden-band-cross-flip",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "current_equity": current_equity,
                "current_gross_exposure": current_gross_exposure,
                "reserved_open_order_exposure": reserved_open_order_exposure,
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
        self._prev_ma1 = None
        self._prev_ma2 = None
