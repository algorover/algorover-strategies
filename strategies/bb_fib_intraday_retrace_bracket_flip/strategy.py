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


class BbFibIntradayRetraceBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 3
    bb_mult: PositiveFloat = 2.0
    fib_lookback: PositiveInt = 3
    fib_retrace_1: PositiveFloat = 0.236
    fib_retrace_3: PositiveFloat = 0.618
    stop_loss_pct: PositiveFloat = 0.005
    take_profit_pct: PositiveFloat = 0.01
    warmup_days: PositiveInt = 90


class BbFibIntradayRetraceBracketFlip(Strategy):
    """BB breach with Fibonacci retrace filter and percent brackets.

    FMZ index 4455 (Bollinger-Bands-and-Fibonacci-Intraday-Trend-Following-Strategy.md).
    Pine: long when ``close < lower and close > fibLevel1``; short when
    ``close > upper and close < fibLevel3``; ``strategy.exit`` refreshes stop/limit
    from each bar's close. Source ``period: 10m`` (Binance unsupported) remapped to
    ``1-HOUR-LAST-EXTERNAL``; ``length``/``fib_lookback`` 20→3; forex pips SL/TP
    converted to ``stop_loss_pct``/``take_profit_pct``.
    """

    def __init__(self, config: BbFibIntradayRetraceBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        fib_len = int(config.fib_lookback)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._highs: deque[float] = deque(maxlen=fib_len)
        self._lows: deque[float] = deque(maxlen=fib_len)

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
        state = self._advance(bar, trade=True)
        if state is None:
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        upper, lower, fib_level_1, fib_level_3 = state
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if self._check_bracket(
                is_long=is_long,
                close=close,
                high=high,
                low=low,
            ):
                return

        if self._has_pending():
            return

        buy = close < lower and close > fib_level_1
        sell = close > upper and close < fib_level_3

        if buy:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
        elif sell:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)

    def _bands(self) -> tuple[float, float, float] | None:
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len:
            return None
        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = sqrt(sum((v - basis) ** 2 for v in window) / bb_len)
        offset = float(self.config.bb_mult) * dev
        return basis, basis + offset, basis - offset

    def _fib_levels(self) -> tuple[float, float] | None:
        fib_len = int(self.config.fib_lookback)
        if len(self._highs) < fib_len or len(self._lows) < fib_len:
            return None
        fib_high = max(self._highs)
        fib_low = min(self._lows)
        span = fib_high - fib_low
        fib_1 = fib_low + span * float(self.config.fib_retrace_1)
        fib_3 = fib_low + span * float(self.config.fib_retrace_3)
        return fib_1, fib_3

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[float, float, float, float] | None:
        close = bar.close.as_double()
        self._closes.append(close)
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        bands = self._bands()
        fib = self._fib_levels()
        if bands is None or fib is None:
            return None
        _, upper, lower = bands
        fib_level_1, fib_level_3 = fib
        if not trade:
            return None
        return upper, lower, fib_level_1, fib_level_3

    def _check_bracket(self, *, is_long: bool, close: float, high: float, low: float) -> bool:
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if is_long:
            tp_price = close * (1.0 + tp)
            sl_price = close * (1.0 - sl)
            if high >= tp_price or low <= sl_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        else:
            tp_price = close * (1.0 - tp)
            sl_price = close * (1.0 + sl)
            if low <= tp_price or high >= sl_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return True
        return False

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
            emit_order_sizing_rejection(strategy_slug='bb-fib-intraday-retrace-bracket-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-fib-intraday-retrace-bracket-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._highs.clear()
        self._lows.clear()
