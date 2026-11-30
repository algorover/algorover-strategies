from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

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


class BbDualSmaUpperLongConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 21
    bb_mult: PositiveFloat = 2.0
    fast_sma_length: PositiveInt = 6
    slow_sma_length: PositiveInt = 45
    warmup_days: PositiveInt = 90


class BbDualSmaUpperLong(Strategy):
    """Upper-band close with dual SMA trend filter; long-only.

    FMZ index 4499 (布林带结合快速与慢速移动平均线的多维趋势强化量化交易策略-
    Bollinger-Bands-with-Dual-SMA-Momentum-Enhanced-Quantitative-Trading-Strategy.md).
    Long when ``close > upper and close > slowSma and fastSma > slowSma``. Close
    when ``close < lower or fastSma < slowSma``. BB basis uses default SMA
    (Pine ``maType`` other options are unused). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbDualSmaUpperLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        span = max(int(config.bb_length), int(config.fast_sma_length), int(config.slow_sma_length))
        self._closes: deque[float] = deque(maxlen=span)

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
        long_sig, exit_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        close = bar.close.as_double()
        if long_sig and not is_long and not self._has_pending():
            self._enter(OrderSide.BUY, close)
            is_long = True
        if exit_sig and is_long:
            self.close_all_positions(trade_id, reduce_only=True)

    def _sma(self, length: int) -> float | None:
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        return sum(window) / length

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        fast = self._sma(int(self.config.fast_sma_length))
        slow = self._sma(int(self.config.slow_sma_length))
        if len(self._closes) < bb_len or fast is None or slow is None:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        stdev = sqrt(sum((x - basis) ** 2 for x in window) / bb_len)
        upper = basis + float(self.config.bb_mult) * stdev
        lower = basis - float(self.config.bb_mult) * stdev
        if not trade:
            return False, False
        long_sig = close > upper and close > slow and fast > slow
        exit_sig = close < lower or fast < slow
        return long_sig, exit_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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
            emit_order_sizing_rejection(strategy_slug='bb-dual-sma-upper-long', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-dual-sma-upper-long', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
