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


class BbMultiFilterBodyRsiFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 1.0
    body_sma_length: PositiveInt = 10
    rsi_length: PositiveInt = 7
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    use_body_filter: bool = True
    use_color_filter: bool = True
    use_rsi_filter: bool = True
    allow_long: bool = True
    allow_short: bool = False
    warmup_days: PositiveInt = 90


class BbMultiFilterBodyRsiFlip(Strategy):
    """Noro Bollinger multi-filter entries with body, color, and RSI gates.

    FMZ index 4326 (Multi-filter-Bollinger-Band-Trading-Strategy.md). Long when
    close <= lower band with bearish candle, body filter, and RSI < 30; short when
    close >= upper with bullish candle and RSI > 70. Exit on candle color reversal
    with body filter. Default ``allow_short=false`` matches Pine. Source
    ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``; ``mult=1`` per Pine default.
    """

    def __init__(self, config: BbMultiFilterBodyRsiFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._sources: deque[float] = deque(maxlen=int(config.bb_length) + 2)
        self._body_window: deque[float] = deque(maxlen=int(config.body_sma_length))
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev: float | None = None
        self._rsi_count = 0
        self._rsi_initialized = False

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
        if signals is None or self._has_pending():
            return
        up_sig, dn_sig, exit_sig = signals
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        close = bar.close.as_double()
        if exit_sig and (is_long or is_short):
            self.close_all_positions(trade_id, reduce_only=True)
            is_long = is_short = False
        if up_sig and self.config.allow_long:
            if is_short:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif dn_sig and self.config.allow_short:
            if is_long:
                self.close_all_positions(trade_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._sources) < length:
            return None
        window = list(self._sources)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.bb_mult) * sqrt(var)
        return basis, basis + dev, basis - dev

    def _update_rsi(self, close: float) -> float:
        if self._rsi_prev is None:
            self._rsi_prev = close
            return 50.0
        change = close - self._rsi_prev
        self._rsi_prev = close
        period = int(self.config.rsi_length)
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        self._rsi_count += 1
        if self._rsi_count <= period:
            self._rsi_up += gain
            self._rsi_down += loss
            if self._rsi_count == period:
                self._rsi_up /= period
                self._rsi_down /= period
                self._rsi_initialized = True
        else:
            self._rsi_up = (self._rsi_up * (period - 1) + gain) / period
            self._rsi_down = (self._rsi_down * (period - 1) + loss) / period
            self._rsi_initialized = True
        if not self._rsi_initialized:
            return 50.0
        if self._rsi_down == 0.0:
            return 100.0
        if self._rsi_up == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._rsi_up / self._rsi_down)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool] | None:
        open_px = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ohlc4 = (open_px + high + low + close) / 4.0
        self._sources.append(ohlc4)
        body = abs(close - open_px)
        self._body_window.append(body)
        rsi = self._update_rsi(close)
        bands = self._bands()
        if bands is None or len(self._body_window) < int(self.config.body_sma_length):
            return None
        _, upper, lower = bands
        abody = sum(self._body_window) / len(self._body_window)
        body_ok = body > abody / 2.0 or not self.config.use_body_filter
        bar_dir = 1 if close > open_px else (-1 if close < open_px else 0)
        gb = bar_dir == 1 or not self.config.use_color_filter
        rb = bar_dir == -1 or not self.config.use_color_filter
        ursi = rsi > float(self.config.rsi_overbought) or not self.config.use_rsi_filter
        drsi = rsi < float(self.config.rsi_oversold) or not self.config.use_rsi_filter
        base_up = close <= lower and rb and body_ok and drsi
        base_dn = close >= upper and gb and body_ok and ursi
        if trade:
            trade_id = self.config.instrument_id
            pos = self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
            avg_px = float(pos[0].avg_px_open) if pos else 0.0
            is_long = self.portfolio.is_net_long(trade_id)
            is_short = self.portfolio.is_net_short(trade_id)
            up = base_up and (close < avg_px or not is_long and not is_short)
            dn = base_dn and (close > avg_px or not is_long and not is_short)
            exit_sig = (
                (is_long and bar_dir == 1) or (is_short and bar_dir == -1)
            ) and body_ok
        else:
            up = base_up
            dn = base_dn
            exit_sig = False
        if not trade:
            return up, dn, exit_sig
        return up, dn, exit_sig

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

    def _qty(self, price: float, *, scale: float = 1.0):
        # 开仓统一经过当前权益、已成交和预留敞口门禁；退出路径只使用实际持仓。
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                strategy_size_multiplier=float(scale),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug='bb-multi-filter-body-rsi-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug='bb-multi-filter-body-rsi-flip', instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._sources.clear()
        self._body_window.clear()
        self._rsi_up = self._rsi_down = 0.0
        self._rsi_prev = None
        self._rsi_count = 0
        self._rsi_initialized = False
