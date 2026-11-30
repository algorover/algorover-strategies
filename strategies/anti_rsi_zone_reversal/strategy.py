from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class AntiRsiZoneReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    allow_long: bool = True
    allow_short: bool = True
    rsi_period: PositiveInt = 14
    rsi_limit: PositiveFloat = 25.0
    body_ma_period: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    order_fraction: PositiveFloat = 0.30
    max_total_exposure_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat | None = 10.0
    warmup_days: PositiveInt = 30


class AntiRsiZoneReversal(Strategy):
    """Track missed RSI zone exits with body-size take-profit.

    FMZ index 3186 (RSI-Signal-Tracking-Reversal-Trading-Strategy.md). Long when
    bearish bar exits overbought (or reaffirms long while not overbought); short
    when bullish bar exits oversold. Exit when bar direction matches position and
    body exceeds half the 10-bar average body. Martingale omitted (default off).
    Source ``period: 15m`` → ``15-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: AntiRsiZoneReversalConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._body_sma = SimpleMovingAverage(config.body_ma_period)
        self._prev_rsi: float | None = None
        self._prev_overbought = False
        self._prev_oversold = False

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

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if signals["exit"]:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                is_short = False

        if signals["long"] and self.config.allow_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif signals["short"] and self.config.allow_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        open_ = bar.open.as_double()
        close = bar.close.as_double()
        body = abs(close - open_)
        self._body_sma.update_raw(body)
        self._rsi.update_raw(close)
        if not self._rsi.initialized or not self._body_sma.initialized:
            return None

        rsi = float(self._rsi.value)
        uplimit = 100.0 - float(self.config.rsi_limit)
        dnlimit = float(self.config.rsi_limit)
        overbought = rsi > uplimit
        oversold = rsi < dnlimit
        bar_dir = 1 if close > open_ else -1 if close < open_ else 0
        abody = float(self._body_sma.value)

        prev_ob = self._prev_overbought
        prev_os = self._prev_oversold
        self._prev_rsi = rsi
        self._prev_overbought = overbought
        self._prev_oversold = oversold

        if not trade:
            return None

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        up1 = bar_dir == -1 and not is_long and not is_short and prev_ob and not overbought
        dn1 = bar_dir == 1 and not is_long and not is_short and prev_os and not oversold
        up2 = bar_dir == -1 and is_long and not overbought
        dn2 = bar_dir == 1 and is_short and not oversold

        exit_signal = (
            ((is_long and bar_dir == 1) or (is_short and bar_dir == -1))
            and body > abody / 2.0
        )
        return {
            "long": up1 or up2,
            "short": dn1 or dn2,
            "exit": exit_signal,
        }

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage), order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction), price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity, current_gross_exposure=gross, reserved_open_order_exposure=reserved,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(raw_quantity=decision.raw_quantity, rounder=lambda raw: self.instrument.make_qty(raw, round_down=True))
            minimums = validate_order_minimums(quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier), min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None, min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None)
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="anti_rsi_zone_reversal", error=exc, instrument_id=str(self.config.instrument_id))
            return None
        emit_order_sizing_approved(strategy_slug="anti_rsi_zone_reversal", instrument_id=str(self.config.instrument_id), context={"target_notional": decision.target_notional, "quantity": quantity.as_double(), "actual_notional": minimums.actual_notional, "current_gross_exposure": decision.current_gross_exposure, "reserved_open_order_exposure": decision.reserved_open_order_exposure})
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._body_sma.reset()
        self._prev_rsi = None
        self._prev_overbought = False
        self._prev_oversold = False
