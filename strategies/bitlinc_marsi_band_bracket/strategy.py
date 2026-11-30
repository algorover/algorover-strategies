from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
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


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rma_step(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    return (prev * (period - 1) + value) / period


class BitlincMarsiBandBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_length: PositiveInt = 62
    rsi_length: PositiveInt = 31
    upper_band: PositiveFloat = 89.0
    lower_band: PositiveFloat = 10.0
    take_profit_pct: PositiveFloat = 0.0125
    stop_loss_pct: PositiveFloat = 0.0004
    warmup_days: PositiveInt = 90
    max_total_exposure_fraction: PositiveFloat = 0.30


class BitlincMarsiBandBracket(Strategy):
    """RSI-of-SMA band crossover flip with percent bracket exits.

    FMZ index 3391 (Bitlinc-MARSI-Trading-Strategy.md). ``src=sma(close,62)``,
    Wilder RSI(len=31); long on ``crossover(rsi, lowerband)``, short on
    ``crossunder(rsi, upperband)``. Month/day inputs exist in Pine but are not
    referenced in executable entry/exit logic and are omitted. Bracket uses input
    titles as percent: TP 1.25%, SL 0.04%. Source ``period: 2h`` →
    ``2-HOUR-LAST-EXTERNAL``.

    Changelog 2026-08-14: crossover/crossunder now snapshot ``self._rsi`` (prior
    bar) before ``_advance`` updates — ``self._prev_rsi`` lagged two bars.
    """

    def __init__(self, config: BitlincMarsiBandBracketConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ma = SimpleMovingAverage(int(config.ma_length))
        self._prev_ma_src: float | None = None
        self._up_rma: float | None = None
        self._down_rma: float | None = None
        self._up_seed: deque[float] = deque(maxlen=int(config.rsi_length))
        self._down_seed: deque[float] = deque(maxlen=int(config.rsi_length))
        self._rsi: float | None = None
        self._prev_rsi: float | None = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._pending_side: OrderSide | None = None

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
            self._advance(bar=data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        prior_rsi = self._rsi
        signals = self._advance(bar=bar, trade=True)
        if signals is None or self._has_pending():
            return

        if self._pending_side is not None:
            self._process_pending_side(bar.close.as_double())
            return

        close = bar.close.as_double()
        rsi = signals["rsi"]
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        exited = False
        if is_long:
            if close >= self._take_profit_price or close <= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_long = False
                exited = True
        elif is_short:
            if close <= self._take_profit_price or close >= self._stop_price:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                is_short = False
                exited = True

        if exited:
            self._clear_brackets()
            return

        if prior_rsi is None:
            return

        long_sig = crossed_over(prior_rsi, float(self.config.lower_band), rsi, float(self.config.lower_band))
        short_sig = crossed_under(prior_rsi, float(self.config.upper_band), rsi, float(self.config.upper_band))
        if long_sig:
            if is_short:
                self._close_for_reversal(OrderSide.BUY)
                return
            if not is_long:
                self._enter(OrderSide.BUY, close)
                self._set_bracket(close, OrderSide.BUY)
        elif short_sig:
            if is_long:
                self._close_for_reversal(OrderSide.SELL)
                return
            if not is_short:
                self._enter(OrderSide.SELL, close)
                self._set_bracket(close, OrderSide.SELL)

    def _set_bracket(self, entry: float, side: OrderSide) -> None:
        self._entry_price = entry
        tp = float(self.config.take_profit_pct)
        sl = float(self.config.stop_loss_pct)
        if side == OrderSide.BUY:
            self._take_profit_price = entry * (1.0 + tp)
            self._stop_price = entry * (1.0 - sl)
        else:
            self._take_profit_price = entry * (1.0 - tp)
            self._stop_price = entry * (1.0 + sl)

    def _clear_brackets(self) -> None:
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0

    def _advance(self, *, bar: Bar, trade: bool) -> dict[str, float] | None:
        close = bar.close.as_double()
        self._ma.update_raw(close)
        if not self._ma.initialized:
            return None
        ma_src = float(self._ma.value)
        if self._prev_ma_src is None:
            self._prev_ma_src = ma_src
            return None
        change = ma_src - self._prev_ma_src
        self._prev_ma_src = ma_src
        up = max(change, 0.0)
        down = max(-change, 0.0)
        period = int(self.config.rsi_length)
        if self._up_rma is None:
            self._up_seed.append(up)
            self._down_seed.append(down)
            if len(self._up_seed) < period:
                return None
            self._up_rma = sum(self._up_seed) / period
            self._down_rma = sum(self._down_seed) / period
        else:
            self._up_rma = _rma_step(self._up_rma, up, period)
            self._down_rma = _rma_step(self._down_rma, down, period)

        if self._down_rma == 0.0:
            rsi = 100.0 if self._up_rma > 0.0 else 0.0
        elif self._up_rma == 0.0:
            rsi = 0.0
        else:
            rsi = 100.0 - 100.0 / (1.0 + self._up_rma / self._down_rma)

        if not trade:
            self._rsi = rsi
            return None

        prior = self._rsi
        self._prev_rsi = prior
        self._rsi = rsi
        if prior is None:
            return None
        return {"rsi": rsi}

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        if not self.portfolio.is_flat(self.config.instrument_id):
            return
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

    def _close_for_reversal(self, side: OrderSide) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._pending_side = side
        self._clear_brackets()

    def _process_pending_side(self, price: float) -> bool:
        if self._pending_side is None or not self.portfolio.is_flat(self.config.instrument_id):
            return False
        side = self._pending_side
        self._pending_side = None
        self._enter(side, price)
        self._set_bracket(price, side)
        return True

    def _qty(self, price: float):
        assert self.instrument is not None
        if price <= 0.0:
            return None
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
                strategy_slug="bitlinc-marsi-band-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bitlinc-marsi-band-bracket",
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
        self._ma.reset()
        self._prev_ma_src = None
        self._up_rma = None
        self._down_rma = None
        self._up_seed.clear()
        self._down_seed.clear()
        self._rsi = None
        self._prev_rsi = None
        self._entry_price = 0.0
        self._take_profit_price = 0.0
        self._stop_price = 0.0
        self._pending_side = None
