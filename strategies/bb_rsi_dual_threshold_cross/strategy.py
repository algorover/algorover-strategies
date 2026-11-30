from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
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


class BbRsiDualThresholdCrossConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 16
    rsi_value_range: PositiveFloat = 45.0
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 90


class BbRsiDualThresholdCross(Strategy):
    """Bollinger lower/upper cross with symmetric RSI threshold entries.

    FMZ index 5565 (Quantitative-Trading-Dual-Indicator-Strategy.md). Pine long when
    ``crossover(rsi, 45) and crossover(close, BBlower)``; short when
    ``crossunder(rsi, 55) and crossunder(close, BBupper)``. Stop entries at band
    levels are approximated with market orders on the signal bar. Source
    ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``.
    """

    def __init__(self, config: BbRsiDualThresholdCrossConfig) -> None:
        super().__init__(config)
        if config.rsi_value_range >= 50.0:
            raise ValueError("rsi_value_range must be below 50")
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._prev_rsi: float | None = None
        self._rsi_oversold = float(config.rsi_value_range)
        self._rsi_overbought = 100.0 - float(config.rsi_value_range)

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
        if self._real_loss_exit(bar.close.as_double()):
            return
        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return

        buy, sell = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if buy and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
        elif sell and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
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

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        prev_rsi = self._prev_rsi
        self._closes.append(close)
        self._rsi.update_raw(close)
        bands = self._bands()
        if bands is None or not self._rsi.initialized:
            if bands is not None:
                _, upper, lower = bands
                self._prev_upper = upper
                self._prev_lower = lower
            self._prev_close = close
            return None

        _, upper, lower = bands
        rsi = float(self._rsi.value) * 100.0
        buy = sell = False
        if (
            trade
            and prev_close is not None
            and prev_lower is not None
            and prev_upper is not None
            and prev_rsi is not None
        ):
            buy = crossed_over(prev_rsi, self._rsi_oversold, rsi, self._rsi_oversold) and crossed_over(
                prev_close,
                prev_lower,
                close,
                lower,
            )
            sell = crossed_under(prev_rsi, self._rsi_overbought, rsi, self._rsi_overbought) and crossed_under(
                prev_close,
                prev_upper,
                close,
                upper,
            )

        self._prev_close = close
        self._prev_upper = upper
        self._prev_lower = lower
        self._prev_rsi = rsi
        if not trade:
            return None
        return buy, sell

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
                strategy_slug="bb-rsi-dual-threshold-cross",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-dual-threshold-cross",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _real_loss_exit(self, close: float) -> bool:
        """Flatten after an adverse completed-bar move from the actual fill average."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        average = float(positions[0].avg_px_open)
        if self.portfolio.is_net_long(self.config.instrument_id) and close <= average * (
            1.0 - float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self.portfolio.is_net_short(self.config.instrument_id) and close >= average * (
            1.0 + float(self.config.stop_loss_pct) / 100.0
        ):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        return False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._prev_close = None
        self._prev_upper = None
        self._prev_lower = None
        self._prev_rsi = None
