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


def pine_stdev(values: deque[float], length: int) -> float | None:
    if len(values) < length:
        return None
    window = list(values)[-length:]
    mean = sum(window) / length
    var = sum((x - mean) ** 2 for x in window) / length
    return var ** 0.5


class BbPercentBCmoCrossConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    cmo_length: PositiveInt = 14
    percent_b_low: PositiveFloat = 0.2
    percent_b_high: PositiveFloat = 0.8
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 60


class BbPercentBCmoCross(Strategy):
    """Bollinger %B and Chande Momentum Oscillator dual crossover entries.

    FMZ index 3078 (Momentum-and-Volatility-Based-Trend-Breakthrough-Trading-Strategy.md).
    Long when ``crossover(percentB, 0.2)`` and ``crossover(cmo, 0)``; short when
    ``crossunder(percentB, 0.8)`` and ``crossunder(cmo, 0)``. CMO uses Pine ``ta.cmo``
    formula. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``. A completed-close
    8% loss exit limits adverse moves from the average fill.
    """

    def __init__(self, config: BbPercentBCmoCrossConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._basis = SimpleMovingAverage(config.bb_length)
        self._closes: deque[float] = deque(maxlen=int(config.bb_length) + 5)
        self._prev_percent_b = 0.0
        self._prev_cmo = 0.0
        self._percent_b = 0.0
        self._cmo = 0.0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        if self._has_pending():
            return

        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and self._loss_exit_hit(
            close,
            entry_price=self._average_entry_price(),
            is_long=is_long,
            is_short=is_short,
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if not long_sig and not short_sig:
            return

        if long_sig:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_long:
                self._enter(OrderSide.BUY, close)
        elif short_sig:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not is_short:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prior_pb = self._prev_percent_b
        prior_cmo = self._prev_cmo
        self._closes.append(close)
        self._basis.update_raw(close)

        stdev = pine_stdev(self._closes, int(self.config.bb_length))
        if stdev is None or not self._basis.initialized or len(self._closes) < int(self.config.cmo_length) + 1:
            return False, False

        basis = float(self._basis.value)
        dev = float(self.config.bb_mult) * stdev
        upper = basis + dev
        lower = basis - dev
        band_width = upper - lower
        percent_b = (close - lower) / band_width if band_width > 0.0 else 0.5

        length = int(self.config.cmo_length)
        ups = downs = 0.0
        closes = list(self._closes)
        for i in range(-length, 0):
            change = closes[i] - closes[i - 1]
            if change > 0.0:
                ups += change
            elif change < 0.0:
                downs -= change
        total = ups + downs
        cmo = 0.0 if total == 0.0 else 100.0 * (ups - downs) / total

        long_sig = short_sig = False
        if trade:
            low_th = float(self.config.percent_b_low)
            high_th = float(self.config.percent_b_high)
            long_sig = crossed_over(prior_pb, low_th, percent_b, low_th) and crossed_over(
                prior_cmo, 0.0, cmo, 0.0
            )
            short_sig = crossed_under(prior_pb, high_th, percent_b, high_th) and crossed_under(
                prior_cmo, 0.0, cmo, 0.0
            )

        self._prev_percent_b = percent_b
        self._prev_cmo = cmo
        self._percent_b = percent_b
        self._cmo = cmo
        return long_sig, short_sig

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
        # Opening orders use current equity plus filled and reserved exposure;
        # reduce-only exits continue to derive their quantity from the position.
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
                    if self.instrument.min_quantity
                    else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional
                    else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="bb-percent-b-cmo-cross",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-percent-b-cmo-cross",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _loss_exit_hit(
        self,
        close: float,
        *,
        entry_price: float | None,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        if entry_price is None or entry_price <= 0.0:
            return False
        stop_fraction = float(self.config.stop_loss_pct) / 100.0
        return (is_long and close <= entry_price * (1.0 - stop_fraction)) or (
            is_short and close >= entry_price * (1.0 + stop_fraction)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._prev_percent_b = 0.0
        self._prev_cmo = 0.0
