from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt, StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class CandleBodyStrengthMomentumBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType

    initial_capital: float = 100000.0
    leverage: float = 1.0
    body_pct_threshold: PositiveFloat = 80.0
    strength_avg_length: PositiveInt = 15
    strength_multiplier: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 0.003
    stop_loss_pct: PositiveFloat = 0.01
    order_fraction: PositiveFloat = 0.30
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class CandleBodyStrengthMomentumBracket(Strategy):
    """Strong-body candle momentum entries with percent brackets.

    FMZ index 4033 (Momentum-Reversal-Strategy-Based-on-Multiple-Timeframes.md).
    Long when body percent exceeds threshold, candle strength exceeds twice its 15-bar average,
    and close rises versus prior bar; short when close falls. RSI is plotted in Pine but not used
    in executable entries. Brackets at 0.3% take-profit and 1.0% stop-loss. Source ``period: 1h``
    → ``1-HOUR-LAST-EXTERNAL``.
    """

    def __init__(self, config: CandleBodyStrengthMomentumBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._strength_history: deque[float] = deque(maxlen=int(config.strength_avg_length))
        self._prev_close: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            if is_long and (low <= self._stop_price or high >= self._take_profit_price):
                self._flatten()
                is_long = False
            elif is_short and (high >= self._stop_price or low <= self._take_profit_price):
                self._flatten()
                is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        close = bar.close.as_double()
        if signals["long"] and not is_long:
            if is_short:
                self._flatten()
            self._arm_brackets(close, long=True)
            self._enter(OrderSide.BUY, close)
        elif signals["short"] and not is_short:
            if is_long:
                self._flatten()
            self._arm_brackets(close, long=False)
            self._enter(OrderSide.SELL, close)

    def _candle_strength(self, high: float, low: float) -> float:
        if high <= 0.0:
            return 0.0
        return abs((high - low) * 100.0 / high)

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, bool] | None:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close

        range_ = high - low
        body_pct = abs(open_ - close) / range_ * 100.0 if range_ > 0.0 else 0.0
        strength = self._candle_strength(high, low)
        self._strength_history.append(strength)
        self._prev_close = close

        if len(self._strength_history) < int(self.config.strength_avg_length):
            return None
        if not trade or prev_close is None:
            return None

        average = sum(self._strength_history) / len(self._strength_history)
        strong = strength > average * float(self.config.strength_multiplier)
        threshold = float(self.config.body_pct_threshold)
        long_sig = body_pct > threshold and strong and close > prev_close
        short_sig = body_pct > threshold and strong and close < prev_close
        return {"long": long_sig, "short": short_sig}

    def _arm_brackets(self, price: float, *, long: bool) -> None:
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if long:
            self._take_profit_price = price * (1.0 + tp)
            self._stop_price = price * (1.0 - sl)
        else:
            self._take_profit_price = price * (1.0 - tp)
            self._stop_price = price * (1.0 + sl)

    def _flatten(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital, leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price, contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity), price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(float(self.instrument.min_quantity)
                              if self.instrument.min_quantity is not None else None),
                min_notional=(float(self.instrument.min_notional)
                              if self.instrument.min_notional is not None else None),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug="candle-body-strength-momentum-bracket", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="candle-body-strength-momentum-bracket", instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity
    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

        return True
