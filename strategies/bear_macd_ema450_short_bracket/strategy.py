from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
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


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class BearMacdEma450ShortBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ema_length: PositiveInt = 450
    macd_fast: PositiveInt = 11
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_mult: PositiveFloat = 1.04
    take_profit_mult: PositiveFloat = 0.92
    warmup_days: PositiveInt = 120
    max_hold_bars: PositiveInt = 180


class BearMacdEma450ShortBracket(Strategy):
    """MACD bear cross short below EMA450 with bar high/low bracket exits.

    FMZ index 4896 (Bear-Market-MACD-Short-Strategy.md). Short when MACD crosses under
    signal and close is below EMA(450); stop at entry bar high * 1.04, take-profit at
    entry bar low * 0.92. Source ``period: 2h`` → ``2-HOUR-LAST-EXTERNAL``. Pine date
    filter omitted (always-on). ``notional_fraction`` replaces Pine 30% equity sizing.
    """

    def __init__(self, config: BearMacdEma450ShortBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow_ema = ExponentialMovingAverage(int(config.slow_ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bars_in_position = 0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_short:
            self._bars_in_position += 1
            if self._bracket_hit(high=high, low=low) or self._bars_in_position >= int(self.config.max_hold_bars):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_brackets()
                self._bars_in_position = 0
                return

        short_sig = self._advance(bar, trade=True)
        if short_sig and not is_short and not self._has_pending():
            self._enter_short(bar.close.as_double(), high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        self._slow_ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        if (
            not self._slow_ema.initialized
            or not self._macd_fast.initialized
            or not self._macd_slow.initialized
        ):
            return False

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return False
        signal_line = float(self._macd_signal.value)

        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        short_sig = False
        if prev_macd is not None and prev_signal is not None:
            short_sig = (
                crossed_under(prev_macd, prev_signal, macd_line, signal_line)
                and float(self._slow_ema.value) > close
            )

        self._prev_macd = macd_line
        self._prev_signal = signal_line
        if not trade:
            return False
        return short_sig

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if self._stop_price > 0.0 and high >= self._stop_price:
            return True
        if self._take_profit_price > 0.0 and low <= self._take_profit_price:
            return True
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _enter_short(self, price: float, *, high: float, low: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.SELL,
                quantity=quantity,
            ),
        )
        self._stop_price = high * float(self.config.stop_mult)
        self._take_profit_price = low * float(self.config.take_profit_mult)
        self._bars_in_position = 0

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
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bear-macd-ema450-short-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bear-macd-ema450-short-bracket",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
                "current_gross_exposure": decision.current_gross_exposure,
                "reserved_open_order_exposure": decision.reserved_open_order_exposure,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._slow_ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._prev_macd = None
        self._prev_signal = None
        self._clear_brackets()
        self._bars_in_position = 0
