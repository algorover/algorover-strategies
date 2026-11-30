from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import ceil, floor, sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbLimitMmBasisCloseFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 200
    bb_mult: PositiveFloat = 4.4
    stop_loss_pct: PositiveFloat = 1.5
    max_legs: PositiveInt = 1
    use_stop_loss: bool = True
    warmup_days: PositiveInt = 90


class BbLimitMmBasisCloseFlip(Strategy):
    """Bollinger limit bids/offers that flatten at the SMA basis, with percent stop.

    FMZ index 4508 (布林带限价做市商策略Bollinger-Band-Limit-Market-Maker-Strategy.md).
    BB uses ``hlc3`` SMA(200) ± 4.4 stdev (Pine ``xmult=44`` / 10). Limit buy at
    the lower band and limit sell at the upper band; flatten with a limit at the
    basis when close is within two ticks of it. Pine ``diff=0.5`` is the XBTUSD
    tick grid — replaced by instrument ``price_increment`` for rounding and the
    two-tick proximity window. Stop is ``avg * (1 ± stop_loss_pct/100)`` and
    reverses. Limit fills when the bar high/low touches the price. Default
    pyramiding is 1. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``. Trend
    source / dev source inputs stay at SMA / stdev defaults. Review 2026-08-19:
    allow short entry while long when Pine ``openOrderCondition`` avg exception
    applies (removed erroneous ``not is_net_long`` guard).
    """

    def __init__(self, config: BbLimitMmBasisCloseFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._src: deque[float] = deque(maxlen=int(config.bb_length))
        self._legs = 0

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
        tick = float(self.instrument.price_increment)
        two_spread = 2.0 * tick
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        avg = self._avg_px()
        sl = float(self.config.stop_loss_pct)

        if is_long and close <= basis + two_spread and high >= basis:
            self.close_all_positions(trade_id, reduce_only=True)
            self._legs = 0
            is_long = False
        elif is_short and close >= basis - two_spread and low <= basis:
            self.close_all_positions(trade_id, reduce_only=True)
            self._legs = 0
            is_short = False

        if self.config.use_stop_loss and is_long and avg is not None and low <= avg * (1.0 - sl / 100.0):
            self.close_all_positions(trade_id, reduce_only=True)
            self._legs = 0
            is_long = False
            if not self._has_pending():
                self._enter(OrderSide.SELL, avg * (1.0 - sl / 100.0))
                self._legs = 1
                is_short = True
        elif self.config.use_stop_loss and is_short and avg is not None and high >= avg * (1.0 + sl / 100.0):
            self.close_all_positions(trade_id, reduce_only=True)
            self._legs = 0
            is_short = False
            if not self._has_pending():
                self._enter(OrderSide.BUY, avg * (1.0 + sl / 100.0))
                self._legs = 1
                is_long = True

        if self._has_pending():
            return

        max_legs = int(self.config.max_legs)
        long_ok = close > lower - two_spread and (
            self._legs < max_legs or (is_short and avg is not None and avg > lower * (1.0 + sl / 100.0))
        )
        if long_ok and low <= lower:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
                self._legs = 0
                is_short = False
            if not self.portfolio.is_net_long(trade_id):
                self._enter(OrderSide.BUY, self._round_buy(lower, tick))
                self._legs = max(self._legs, 1)
                is_long = True

        short_ok = close < upper + two_spread and (
            self._legs < max_legs or (is_long and avg is not None and avg * (1.0 + sl / 100.0) < upper)
        )
        if short_ok and high >= upper:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
                self._legs = 0
                is_long = False
            if not self.portfolio.is_net_short(trade_id):
                self._enter(OrderSide.SELL, self._round_sell(upper, tick))
                self._legs = max(self._legs, 1)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float] | None:
        src = (bar.high.as_double() + bar.low.as_double() + bar.close.as_double()) / 3.0
        self._src.append(src)
        length = int(self.config.bb_length)
        if len(self._src) < length:
            return None
        window = list(self._src)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        upper = basis + dev
        lower = basis - dev
        return basis, upper, lower

    def _round_buy(self, price: float, tick: float) -> float:
        if tick <= 0:
            return price
        return floor(price / tick) * tick

    def _round_sell(self, price: float, tick: float) -> float:
        if tick <= 0:
            return price
        return ceil(price / tick) * tick

    def _avg_px(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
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
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-limit-mm-basis-close-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-limit-mm-basis-close-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._src.clear()
        self._legs = 0
