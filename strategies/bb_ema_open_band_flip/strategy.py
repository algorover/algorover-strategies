from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BbEmaOpenBandFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    ema_length: PositiveInt = 5
    warmup_days: PositiveInt = 90


class BbEmaOpenBandFlip(Strategy):
    """BB open-band breach filtered by EMA close — long/short flip.

    FMZ index 4453 (Bollinger-Bands-and-Exponential-Moving-Average-Crossover-Trading-
    Strategy.md). Pine: short when ``open > upper`` and ``close < ema5``; long when
    ``open < lower`` and ``close > ema5``; flip on opposite signal. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbEmaOpenBandFlipConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._stance: str = "none"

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
        if self._has_pending():
            return
        signals = self._advance(bar, trade=True)
        if signals is None:
            return
        long_sig, short_sig = signals
        trade_id = self.config.instrument_id
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if long_sig:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
            self._stance = "long"
        elif short_sig:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)
            self._stance = "short"

    def _bands(self) -> tuple[float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_mult) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis + dev, basis - dev

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        self._closes.append(close)
        self._ema.update_raw(close)
        bands = self._bands()
        if bands is None or not self._ema.initialized:
            return None
        upper, lower = bands
        ema = float(self._ema.value)
        long_sig = open_ < lower and close > ema
        short_sig = open_ > upper and close < ema
        if not trade:
            return None
        return long_sig, short_sig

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
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bb-ema-open-band-flip", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-ema-open-band-flip", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._ema.reset()
        self._stance = "none"
