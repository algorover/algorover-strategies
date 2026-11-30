from __future__ import annotations

from collections import deque
from datetime import datetime
from datetime import timedelta
from datetime import timezone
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


class _WilderRsi:
    def __init__(self, length: int) -> None:
        self.length = length
        self._prev_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None

    def update(self, close: float) -> float | None:
        if self._prev_close is None:
            self._prev_close = close
            return None
        change = close - self._prev_close
        self._prev_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._avg_gain is None or self._avg_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) < self.length:
                return None
            self._avg_gain = sum(self._seed_gains) / self.length
            self._avg_loss = sum(self._seed_losses) / self.length
        else:
            weight = self.length - 1
            self._avg_gain = (self._avg_gain * weight + gain) / self.length
            self._avg_loss = (self._avg_loss * weight + loss) / self.length
        if self._avg_loss == 0.0:
            return 100.0
        if self._avg_gain == 0.0:
            return 0.0
        rs = self._avg_gain / self._avg_loss
        return 100.0 - 100.0 / (1.0 + rs)

    def reset(self) -> None:
        self._prev_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._avg_gain = None
        self._avg_loss = None


class BbRsiStochrsiBracketFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_deviation: PositiveFloat = 3.0
    rsi_length: PositiveInt = 14
    rsi_long_threshold: float = 34.0
    rsi_short_threshold: float = 66.0
    stoch_length: PositiveInt = 14
    stoch_long_threshold: float = 20.0
    stoch_short_threshold: float = 80.0
    take_profit_pct: PositiveFloat = 0.01
    stop_loss_pct: PositiveFloat = 0.002
    one_trade_per_day: bool = True
    warmup_days: PositiveInt = 30


class BbRsiStochrsiBracketFlip(Strategy):
    """BB + RSI + close-only stochastic with bracket exits and daily trade cap.

    FMZ index 3481 (Bollinger-Bands-RSI-Stochastic-RSI-Strategy-Based-on-Volatility-and-Momentum-Indicators.md).
    Long when ``rsi < 34 and stoch_k < 20 and close <= lower``; short when ``rsi > 66
    and stoch_k > 80 and close >= upper``. Brackets at 1% TP / 0.2% SL per Pine literals.
    One entry per calendar day. Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Managed ``order_fraction`` preserves the source's bounded notional sizing.
    """

    def __init__(self, config: BbRsiStochrsiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 1)
        self._stoch_closes: deque[float] = deque(maxlen=int(config.stoch_length))
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._last_trade_day: int | None = None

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
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long:
            if high >= self._take_profit_price or low <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_long = False
        elif is_short:
            if low <= self._take_profit_price or high >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_bracket()
                is_short = False
        if self._has_pending():
            return
        bar_day = self._bar_day(bar)
        if self.config.one_trade_per_day and self._last_trade_day == bar_day:
            return
        tp_pct = float(self.config.take_profit_pct)
        sl_pct = float(self.config.stop_loss_pct)
        if state["long_signal"] and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = close * (1.0 + tp_pct)
            self._stop_price = close * (1.0 - sl_pct)
            self._enter(OrderSide.BUY, close)
            self._last_trade_day = bar_day
        elif state["short_signal"] and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._take_profit_price = close * (1.0 - tp_pct)
            self._stop_price = close * (1.0 + sl_pct)
            self._enter(OrderSide.SELL, close)
            self._last_trade_day = bar_day

    def _bar_day(self, bar: Bar) -> int:
        ts = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=timezone.utc)
        return ts.day

    def _bands(self) -> tuple[float, float, float] | None:
        length = int(self.config.bb_length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        dev = float(self.config.bb_deviation) * sqrt(sum((x - basis) ** 2 for x in window) / length)
        return basis, basis + dev, basis - dev

    def _stoch_k(self) -> float | None:
        length = int(self.config.stoch_length)
        if len(self._stoch_closes) < length:
            return None
        window = list(self._stoch_closes)
        lowest = min(window)
        highest = max(window)
        if highest == lowest:
            return 50.0
        return 100.0 * (window[-1] - lowest) / (highest - lowest)

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        self._closes.append(close)
        self._stoch_closes.append(close)
        rsi = self._rsi.update(close)
        bands = self._bands()
        stoch_k = self._stoch_k()
        if rsi is None or bands is None or stoch_k is None:
            return None
        _, upper, lower = bands
        long_signal = (
            rsi < float(self.config.rsi_long_threshold)
            and stoch_k < float(self.config.stoch_long_threshold)
            and close <= lower
        )
        short_signal = (
            rsi > float(self.config.rsi_short_threshold)
            and stoch_k > float(self.config.stoch_short_threshold)
            and close >= upper
        )
        if not trade:
            return None
        return {"long_signal": long_signal, "short_signal": short_signal}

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

    def _reset_bracket(self) -> None:
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
                strategy_slug="bb-rsi-stochrsi-bracket-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-stochrsi-bracket-flip",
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
        self._rsi.reset()
        self._closes.clear()
        self._stoch_closes.clear()
        self._reset_bracket()
        self._last_trade_day = None
