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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BbBandCrossAlternateStopFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.0
    warmup_days: PositiveInt = 30


class BbBandCrossAlternateStopFlip(Strategy):
    """BB lower/upper cross with alternating long-short gate and entry-price stop.

    FMZ index 4829 (波道策略与止损The-Bollinger-Bands-Stop-Loss-Strategy.md).
    Pine: long on ``crossover(close, lower)`` only when ``nextExpectedIsLong``;
    short on ``crossunder(close, upper)`` when expecting short; toggles expectation
    after each fill. Stop closes long when ``close < entry*(1-pct)`` and short when
    ``close > entry*(1+pct)``; Pine sets stop bands only on direction flips, not
    from flat. Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbBandCrossAlternateStopFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("notional_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=int(config.length))
        self._prev_close: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
        self._next_expected_long = True
        self._stop_loss_low = 0.0
        self._stop_loss_high = 0.0
        self._was_long = False
        self._was_short = False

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
            self._advance(data.close.as_double(), trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if self._has_pending():
            return

        prior_close = self._prev_close
        prior_upper = self._prev_upper
        prior_lower = self._prev_lower
        bands = self._advance(bar.close.as_double(), trade=True)
        if bands is None or prior_close is None or prior_upper is None or prior_lower is None:
            return

        upper, lower = bands
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        pct = float(self.config.stop_loss_pct) / 100.0

        if is_long and self._stop_loss_low > 0.0 and close < self._stop_loss_low:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_long = False

        if is_short and self._stop_loss_high > 0.0 and close > self._stop_loss_high:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            is_short = False

        buy_entry = (
            self._next_expected_long
            and _crossed_over(prior_close, prior_lower, close, lower)
        )
        sell_entry = (
            not self._next_expected_long
            and _crossed_under(prior_close, prior_upper, close, upper)
        )

        if buy_entry:
            self._next_expected_long = False
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._set_stop_bands(close, pct)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
            is_long = self.portfolio.is_net_long(self.config.instrument_id)
            is_short = False
        elif sell_entry:
            self._next_expected_long = True
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._set_stop_bands(close, pct)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
            is_short = self.portfolio.is_net_short(self.config.instrument_id)
            is_long = False

        self._was_long = is_long
        self._was_short = is_short

    def _set_stop_bands(self, entry: float, pct: float) -> None:
        self._stop_loss_low = entry * (1.0 - pct)
        self._stop_loss_high = entry * (1.0 + pct)

    def _bands(self) -> tuple[float, float] | None:
        length = int(self.config.length)
        if len(self._closes) < length:
            return None
        window = list(self._closes)[-length:]
        basis = sum(window) / length
        var = sum((x - basis) ** 2 for x in window) / length
        dev = float(self.config.mult) * sqrt(var)
        return basis + dev, basis - dev

    def _advance(self, close: float, trade: bool) -> tuple[float, float] | None:
        self._closes.append(close)
        bands = self._bands()
        if bands is None:
            return None
        upper, lower = bands
        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return None
        return upper, lower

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
            emit_order_sizing_rejection(strategy_slug='bb-band-cross-alternate-stop-flip', error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(
            strategy_slug='bb-band-cross-alternate-stop-flip', instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional},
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
        self._next_expected_long = True
        self._stop_loss_low = 0.0
        self._stop_loss_high = 0.0
        self._was_long = False
        self._was_short = False
