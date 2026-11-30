from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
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


def percent_rank(values: deque[float], current: float) -> float:
    if not values:
        return 50.0
    window = list(values)
    below = sum(1 for v in window if v < current)
    equal = sum(1 for v in window if v == current)
    if len(window) == 1:
        return 50.0
    return 100.0 * (below + 0.5 * equal) / len(window)


def stdev(values: deque[float]) -> float:
    if len(values) < 2:
        return 0.0
    window = list(values)
    mean = sum(window) / len(window)
    var = sum((v - mean) ** 2 for v in window) / len(window)
    return var**0.5


class BbpZscoreVolMultTpFlipConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 21
    zscore_length: PositiveInt = 252
    zscore_threshold: PositiveFloat = 1.618
    use_take_profit: bool = True
    atr_length: PositiveInt = 20
    atr_mult1: PositiveFloat = 1.618
    atr_mult2: PositiveFloat = 2.382
    atr_mult3: PositiveFloat = 3.618
    tp1_size_pct: PositiveFloat = 13.0
    tp2_size_pct: PositiveFloat = 13.0
    tp3_size_pct: PositiveFloat = 13.0
    vol_period: PositiveInt = 100
    vol_high: PositiveFloat = 2.0
    vol_med: PositiveFloat = 1.5
    vol_low: PositiveFloat = 1.0
    vol_high_mult: PositiveFloat = 1.5
    vol_med_mult: PositiveFloat = 1.3
    vol_low_mult: PositiveFloat = 1.0
    perc_period: PositiveInt = 100
    perc_high: PositiveFloat = 90.0
    perc_med: PositiveFloat = 80.0
    perc_low: PositiveFloat = 70.0
    perc_high_mult: PositiveFloat = 1.5
    perc_med_mult: PositiveFloat = 1.3
    perc_low_mult: PositiveFloat = 1.0
    warmup_days: PositiveInt = 400
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 180


class BbpZscoreVolMultTpFlip(Strategy):
    """BBP z-score cross flip with volume/percentile ATR take-profit legs.

    FMZ index 3489 (Bull-Bear-Power-Trading-Strategy-with-Volume-Percentile-Based-
    Dynamic-Take-Profit-System.md). Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.
    Long on ``crossover(zscore, threshold)``; short on ``crossunder(zscore, -threshold)``;
    signal exits at z-score zero cross; optional three ATR take-profit slices sized by
    volume/price percentile factor. ``notional_fraction`` replaces Pine percent-of-equity.
    """

    def __init__(self, config: BbpZscoreVolMultTpFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._vol_sma = SimpleMovingAverage(int(config.vol_period))
        self._bbp_values: deque[float] = deque(maxlen=int(config.zscore_length))
        self._price_perc: deque[float] = deque(maxlen=int(config.perc_period))
        self._vol_perc: deque[float] = deque(maxlen=int(config.perc_period))
        self._prev_zscore: float | None = None
        self._tp1_hit = False
        self._tp2_hit = False
        self._tp3_hit = False
        self._bars_in_position = 0
        self._pending_reversal_side: OrderSide | None = None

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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if is_long or is_short:
            self._bars_in_position += 1
            avg = self._avg_entry()
            stop_pct = float(self.config.stop_loss_pct) / 100.0
            stop_hit = avg is not None and (
                (is_long and close <= avg * (1.0 - stop_pct))
                or (is_short and close >= avg * (1.0 + stop_pct))
            )
            time_exit = self._bars_in_position >= int(self.config.max_hold_bars)
            if stop_hit or time_exit:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_tp_flags()
                self._bars_in_position = 0
                self._pending_reversal_side = None
                self._prev_zscore = state["zscore"]
                return

        if self._pending_reversal_side is not None:
            if not self._has_pending() and not is_long and not is_short:
                side = self._pending_reversal_side
                if self._enter(side, close):
                    self._pending_reversal_side = None
            self._prev_zscore = state["zscore"]
            return

        if self.config.use_take_profit and (is_long or is_short):
            self._manage_take_profits(high=high, low=low, is_long=is_long, state=state)

        zscore = state["zscore"]
        prev_z = self._prev_zscore
        if prev_z is not None:
            if is_long and crossed_under(prev_z, 0.0, zscore, 0.0):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_tp_flags()
                is_long = False
            elif is_short and crossed_over(prev_z, 0.0, zscore, 0.0):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._reset_tp_flags()
                is_short = False

        if self._has_pending():
            self._prev_zscore = zscore
            return

        threshold = float(self.config.zscore_threshold)
        if prev_z is not None:
            if crossed_over(prev_z, threshold, zscore, threshold) and not is_long:
                if is_short:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._pending_reversal_side = OrderSide.BUY
                    self._bars_in_position = 0
                    self._prev_zscore = zscore
                    return
                self._reset_tp_flags()
                self._enter(OrderSide.BUY, close)
            elif crossed_under(prev_z, -threshold, zscore, -threshold) and not is_short:
                if is_long:
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._pending_reversal_side = OrderSide.SELL
                    self._bars_in_position = 0
                    self._prev_zscore = zscore
                    return
                self._reset_tp_flags()
                self._enter(OrderSide.SELL, close)

        self._prev_zscore = zscore

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()

        self._ema.update_raw(close)
        self._atr.handle_bar(bar)
        self._vol_sma.update_raw(volume)
        if not self._ema.initialized or not self._atr.initialized or not self._vol_sma.initialized:
            return None

        ema_close = float(self._ema.value)
        bbp = (high - ema_close) + (low - ema_close)
        self._bbp_values.append(bbp)
        if len(self._bbp_values) < int(self.config.zscore_length):
            return None

        mean = sum(self._bbp_values) / len(self._bbp_values)
        std = stdev(self._bbp_values)
        zscore = (bbp - mean) / std if std > 0.0 else 0.0

        self._price_perc.append(close)
        self._vol_perc.append(volume)
        price_rank = percent_rank(self._price_perc, close)
        vol_rank = percent_rank(self._vol_perc, volume)
        vol_mult = volume / float(self._vol_sma.value) if float(self._vol_sma.value) > 0 else 0.0
        tp_factor = self._tp_factor(vol_mult=vol_mult, price_perc=price_rank)

        if not trade:
            self._prev_zscore = zscore
        return {
            "zscore": zscore,
            "tp_factor": tp_factor,
            "atr": float(self._atr.value),
        }

    def _tp_factor(self, *, vol_mult: float, price_perc: float) -> float:
        cfg = self.config
        if vol_mult > cfg.vol_high:
            vol_score = float(cfg.vol_high_mult)
        elif vol_mult > cfg.vol_med:
            vol_score = float(cfg.vol_med_mult)
        elif vol_mult > cfg.vol_low:
            vol_score = float(cfg.vol_low_mult)
        else:
            vol_score = 0.8
        if price_perc > cfg.perc_high:
            price_score = float(cfg.perc_high_mult)
        elif price_perc > cfg.perc_med:
            price_score = float(cfg.perc_med_mult)
        elif price_perc > cfg.perc_low:
            price_score = float(cfg.perc_low_mult)
        else:
            price_score = 0.8
        return (vol_score + price_score) / 2.0

    def _manage_take_profits(
        self,
        *,
        high: float,
        low: float,
        is_long: bool,
        state: dict[str, float],
    ) -> None:
        avg = self._avg_entry()
        if avg is None or avg <= 0.0:
            return
        move = state["atr"] * state["tp_factor"]
        if is_long:
            tp1 = avg + move * float(self.config.atr_mult1)
            tp2 = avg + move * float(self.config.atr_mult2)
            tp3 = avg + move * float(self.config.atr_mult3)
            if not self._tp1_hit and high >= tp1:
                self._close_fraction(float(self.config.tp1_size_pct) / 100.0)
                self._tp1_hit = True
            if not self._tp2_hit and high >= tp2:
                self._close_fraction(float(self.config.tp2_size_pct) / 100.0)
                self._tp2_hit = True
            if not self._tp3_hit and high >= tp3:
                self._close_fraction(float(self.config.tp3_size_pct) / 100.0)
                self._tp3_hit = True
        else:
            tp1 = avg - move * float(self.config.atr_mult1)
            tp2 = avg - move * float(self.config.atr_mult2)
            tp3 = avg - move * float(self.config.atr_mult3)
            if not self._tp1_hit and low <= tp1:
                self._close_fraction(float(self.config.tp1_size_pct) / 100.0)
                self._tp1_hit = True
            if not self._tp2_hit and low <= tp2:
                self._close_fraction(float(self.config.tp2_size_pct) / 100.0)
                self._tp2_hit = True
            if not self._tp3_hit and low <= tp3:
                self._close_fraction(float(self.config.tp3_size_pct) / 100.0)
                self._tp3_hit = True

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _close_fraction(self, fraction: float) -> None:
        assert self.instrument is not None
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions or fraction <= 0.0:
            return
        pos = positions[0]
        raw = float(pos.quantity.as_double()) * min(fraction, 1.0)
        if raw <= 0.0:
            return
        try:
            qty = round_order_quantity(
                raw_quantity=raw,
                rounder=lambda amount: self.instrument.make_qty(amount, round_down=True),
            )
        except OrderSizingError:
            return
        side = OrderSide.SELL if pos.is_long else OrderSide.BUY
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
                reduce_only=True,
            ),
        )

    def _reset_tp_flags(self) -> None:
        self._tp1_hit = False
        self._tp2_hit = False
        self._tp3_hit = False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )
            self._bars_in_position = 0
            return True
        return False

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
                strategy_slug="bbp-zscore-vol-mult-tp-flip",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bbp-zscore-vol-mult-tp-flip",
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
        self._ema.reset()
        self._atr.reset()
        self._vol_sma.reset()
        self._bbp_values.clear()
        self._price_perc.clear()
        self._vol_perc.clear()
        self._prev_zscore = None
        self._reset_tp_flags()
        self._bars_in_position = 0
        self._pending_reversal_side = None
