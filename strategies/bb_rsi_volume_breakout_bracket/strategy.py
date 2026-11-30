from __future__ import annotations

from collections import deque
from datetime import timedelta
from statistics import pstdev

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


class _WilderRsi:
    """RSI on 0-100 scale matching Pine ta.rsi."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._prev_close: float | None = None
        self._avg_gain: float | None = None
        self._avg_loss: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, close: float) -> None:
        if self._prev_close is None:
            self._prev_close = close
            return
        delta = close - self._prev_close
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if self._avg_gain is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self.period:
                self._avg_gain = sum(self._seed_gains) / self.period
                self._avg_loss = sum(self._seed_losses) / self.period
                if self._avg_loss == 0.0:
                    self.value = 100.0
                else:
                    rs = self._avg_gain / self._avg_loss
                    self.value = 100.0 - 100.0 / (1.0 + rs)
        else:
            assert self._avg_loss is not None
            self._avg_gain = (self._avg_gain * (self.period - 1) + gain) / self.period
            self._avg_loss = (self._avg_loss * (self.period - 1) + loss) / self.period
            if self._avg_loss == 0.0:
                self.value = 100.0
            else:
                rs = self._avg_gain / self._avg_loss
                self.value = 100.0 - 100.0 / (1.0 + rs)
        self._prev_close = close

    def reset(self) -> None:
        self.value = None
        self._prev_close = None
        self._avg_gain = None
        self._avg_loss = None
        self._seed_gains.clear()
        self._seed_losses.clear()


class BbRsiVolumeBreakoutBracketConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 70.0
    rsi_oversold: PositiveFloat = 30.0
    volume_length: PositiveInt = 20
    stop_loss_pct: PositiveFloat = 0.02
    take_profit_pct: PositiveFloat = 0.04
    trail_pct: PositiveFloat = 0.015
    warmup_days: PositiveInt = 90


class BbRsiVolumeBreakoutBracket(Strategy):
    """BB mean-reversion and volume breakout with reversal brackets.

    FMZ index 5295 (Dynamic-Multi-Indicator-Trading-Strategy-Combining-Bollinger-Bands-and-RSI.md).
    Long on lower-band cross with RSI oversold; short on upper-band cross with RSI overbought;
    breakout entries on band pierce with volume > SMA(volume). Bracket SL/TP/trail applies only
    to reversal entries (Pine ``strategy.exit`` on Long/Short IDs). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Squeeze plot omitted (no trades). Opening orders use
    managed current-equity sizing with filled and reserved exposure checks.
    """

    def __init__(self, config: BbRsiVolumeBreakoutBracketConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len + 2)
        self._volumes: deque[float] = deque(maxlen=int(config.volume_length))
        self._rsi = _WilderRsi(int(config.rsi_length))
        self._vol_sma = SimpleMovingAverage(int(config.volume_length))
        self._prev_close: float | None = None
        self._prev_lower: float | None = None
        self._prev_upper: float | None = None
        self._entry_kind: str | None = None
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0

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

        (
            rev_long,
            rev_short,
            breakout_long,
            breakout_short,
            lower,
            upper,
        ) = signals
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._refresh_entry_price_from_position()
            if self._bracket_exit(close, is_long):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._entry_kind = None
                is_long = is_short = False

        if rev_long or breakout_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_long(self.config.instrument_id):
                self._enter(OrderSide.BUY, close)
                self._entry_kind = "reversal" if rev_long else "breakout"
                self._entry_price = close
                self._trail_peak = close
        elif rev_short or breakout_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            if not self.portfolio.is_net_short(self.config.instrument_id):
                self._enter(OrderSide.SELL, close)
                self._entry_kind = "reversal" if rev_short else "breakout"
                self._entry_price = close
                self._trail_trough = close

        _ = lower, upper

    def _bracket_exit(self, close: float, is_long: bool) -> bool:
        if self._entry_kind != "reversal" or self._entry_price <= 0.0:
            return False
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        trail = float(self.config.trail_pct)
        entry = self._entry_price
        if is_long:
            self._trail_peak = max(self._trail_peak, close)
            stop = max(entry * (1.0 - sl), self._trail_peak * (1.0 - trail))
            if close <= stop or close >= entry * (1.0 + tp):
                return True
        else:
            self._trail_trough = min(self._trail_trough, close)
            stop = min(entry * (1.0 + sl), self._trail_trough * (1.0 + trail))
            if close >= stop or close <= entry * (1.0 - tp):
                return True
        return False

    def _refresh_entry_price_from_position(self) -> None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if positions:
            self._entry_price = float(positions[0].avg_px_open)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool, float, float] | None:
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._closes.append(close)
        self._volumes.append(volume)
        self._rsi.update(close)
        self._vol_sma.update_raw(volume)
        bb_len = int(self.config.bb_length)
        if len(self._closes) < bb_len or not self._rsi.initialized or not self._vol_sma.initialized:
            return None

        window = list(self._closes)[-bb_len:]
        basis = sum(window) / bb_len
        dev = float(self.config.bb_mult) * pstdev(window)
        upper = basis + dev
        lower = basis - dev
        prev_close = self._prev_close
        prev_lower = self._prev_lower
        prev_upper = self._prev_upper
        rsi = float(self._rsi.value)
        high_volume = volume > float(self._vol_sma.value)

        rev_long = rev_short = breakout_long = breakout_short = False
        if prev_close is not None and prev_lower is not None and prev_upper is not None:
            rev_long = crossed_over(prev_close, prev_lower, close, lower) and rsi < float(
                self.config.rsi_oversold
            )
            rev_short = crossed_under(prev_close, prev_upper, close, upper) and rsi > float(
                self.config.rsi_overbought
            )
            breakout_long = crossed_over(prev_close, prev_upper, close, upper) and high_volume
            breakout_short = crossed_under(prev_close, prev_lower, close, lower) and high_volume

        self._prev_close = close
        self._prev_lower = lower
        self._prev_upper = upper
        if not trade:
            return None
        return rev_long, rev_short, breakout_long, breakout_short, lower, upper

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
                strategy_slug="bb-rsi-volume-breakout-bracket",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bb-rsi-volume-breakout-bracket",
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
        self._closes.clear()
        self._volumes.clear()
        self._rsi.reset()
        self._vol_sma.reset()
        self._prev_close = None
        self._prev_lower = None
        self._prev_upper = None
        self._entry_kind = None
        self._entry_price = 0.0
        self._trail_peak = 0.0
        self._trail_trough = 0.0
