from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import HullMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def ema_next(prev: float | None, value: float, period: int) -> float:
    """One EMA step; seeds with the first observed value."""
    if period < 1:
        raise ValueError("period must be >= 1")
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def ssl_channel_levels(
    *,
    close: float,
    sma_high: float,
    sma_low: float,
    prev_hlv: int,
) -> tuple[int, float, float]:
    """Return (hlv, ssl_up, ssl_down) for one completed bar."""
    if close > sma_high:
        hlv = 1
    elif close < sma_low:
        hlv = -1
    else:
        hlv = prev_hlv
    if hlv < 0:
        return hlv, sma_low, sma_high
    return hlv, sma_high, sma_low


def wave_trend_ci(*, ap: float, esa: float, d: float) -> float:
    """WaveTrend CI term; returns 0 when the deviation EMA is non-positive."""
    if d <= 0.0:
        return 0.0
    return (ap - esa) / (0.015 * d)


def crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    """True when series a crosses above series b on this bar."""
    return prev_a <= prev_b and a > b


def crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    """True when series a crosses below series b on this bar."""
    return prev_a >= prev_b and a < b


def entry_signal(
    *,
    ssl_cross_up: bool,
    ssl_cross_down: bool,
    wt_cross_up: bool,
    wt_cross_down: bool,
    hybrid_bull: bool,
    hybrid_bear: bool,
    candle_height_ok: bool,
    inside_keltner: bool,
    tp_valid_long: bool,
    tp_valid_short: bool,
    allow_long: bool,
    allow_short: bool,
) -> str | None:
    """Combine FMZ six-condition entry gates into a direction string."""
    if (
        allow_long
        and ssl_cross_up
        and wt_cross_up
        and hybrid_bull
        and candle_height_ok
        and inside_keltner
        and tp_valid_long
    ):
        return "LONG"
    if (
        allow_short
        and ssl_cross_down
        and wt_cross_down
        and hybrid_bear
        and candle_height_ok
        and inside_keltner
        and tp_valid_short
    ):
        return "SHORT"
    return None


def risk_exit(
    *,
    close: float,
    entry: float,
    is_long: bool,
    stop_distance: float,
    take_profit_distance: float,
) -> bool:
    """Exit when ATR stop or risk-reward target is hit on the close."""
    if entry <= 0.0 or close <= 0.0 or stop_distance <= 0.0 or take_profit_distance <= 0.0:
        return False
    if is_long:
        return close <= entry - stop_distance or close >= entry + take_profit_distance
    return close >= entry + stop_distance or close <= entry - take_profit_distance


STRATEGY_SLUG = "ssl-wave-trend"


class SslWaveTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """SSL Channel + WaveTrend trend strategy with ATR risk exits."""

    instrument_id: InstrumentId
    bar_type: BarType
    ssl_period: PositiveInt = 10
    wt_channel_length: PositiveInt = 10
    wt_average_length: PositiveInt = 21
    wt_signal_length: PositiveInt = 4
    hybrid_hma_period: PositiveInt = 60
    hybrid_range_mult: PositiveFloat = 0.2
    keltner_period: PositiveInt = 20
    keltner_atr_period: PositiveInt = 10
    keltner_mult: PositiveFloat = 1.5
    ema_period: PositiveInt = 200
    atr_period: PositiveInt = 14
    atr_stop_mult: PositiveFloat = 1.7
    risk_reward: PositiveFloat = 2.5
    max_candle_body_pct: PositiveFloat = 1.0
    use_hybrid_filter: bool = True
    use_keltner_filter: bool = True
    use_candle_height_filter: bool = True
    use_ema_tp_filter: bool = True
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SslWaveTrend(Strategy):
    """Bar-only port of FMZ SSL Channel + Wave Trend strategy.

    Long/short when SSL Channel crosses with WaveTrend confirmation, optional
    HMA hybrid baseline, Keltner containment, candle-body size, and EMA take-
    profit clearance filters. Stops use ATR * multiplier; targets use the
    configured risk-reward multiple of that stop distance.

    2026-08-11: fixed two bugs — both ``AverageTrueRange`` instances
    defaulted to SIMPLE (SMA) smoothing while Pine's ``ta.atr`` is always
    Wilder/RMA-smoothed (now pass ``ma_type=MovingAverageType.WILDER``);
    and the candle-body filter divided by ``open`` for both directions,
    while the source divides bearish candles by ``close`` instead (now
    direction-aware). Two further simplifications remain, only documented
    here: the SSL Hybrid range band uses ``high-low`` instead of the
    source's gap-aware true range, and there is no reverse-signal flip exit
    (only the ATR stop/target close the position; the source also flips on
    an opposite six-condition signal).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the preset
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    The ATR stop/target is measured from the actual average fill (restart-safe; the
    current ATR distance is used when no entry distance was recorded). A hit, or a net
    position without a strategy position record, latches cancel + reduce-only close
    until flat with nothing pending.
    """

    def __init__(self, config: SslWaveTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not config.allow_long and not config.allow_short:
            raise ValueError("enable at least one of allow_long / allow_short")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type

        self.sma_high = SimpleMovingAverage(config.ssl_period)
        self.sma_low = SimpleMovingAverage(config.ssl_period)
        self.hybrid_hma = HullMovingAverage(config.hybrid_hma_period)
        self.range_ema = ExponentialMovingAverage(config.hybrid_hma_period)
        self.keltner_ema = ExponentialMovingAverage(config.keltner_period)
        self.keltner_atr = AverageTrueRange(
            config.keltner_atr_period, ma_type=MovingAverageType.WILDER
        )
        self.trend_ema = ExponentialMovingAverage(config.ema_period)
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)

        self._ssl_hlv = 0
        self._esa: float | None = None
        self._d: float | None = None
        self._tci: float | None = None
        self._wt1_history: deque[float] = deque(maxlen=config.wt_signal_length)
        self._entry_price = 0.0
        self._stop_distance = 0.0
        self._take_profit_distance = 0.0
        self._exit_pending = False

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        # Indicator values before this bar's update are the previous completed bar.
        prior = self._current_state()
        self._update_indicators(bar)
        state = self._current_state()
        if prior is None or state is None:
            return
        prev_ssl_up = prior["ssl_up"]
        prev_ssl_down = prior["ssl_down"]
        prev_wt1 = prior["wt1"]
        prev_wt2 = prior["wt2"]
        iid = self.config.instrument_id
        if self._exit_pending:
            in_position = self.portfolio.is_net_long(iid) or self.portfolio.is_net_short(iid)
            if self._latch_exit(in_position):
                return
        if self._has_pending_orders():
            return

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        open_ = bar.open.as_double()

        ssl_up = state["ssl_up"]
        ssl_down = state["ssl_down"]
        wt1 = state["wt1"]
        wt2 = state["wt2"]

        ssl_cross_up = crossed_over(prev_ssl_up, prev_ssl_down, ssl_up, ssl_down)
        ssl_cross_down = crossed_under(prev_ssl_up, prev_ssl_down, ssl_up, ssl_down)
        wt_cross_up = crossed_over(prev_wt1, prev_wt2, wt1, wt2)
        wt_cross_down = crossed_under(prev_wt1, prev_wt2, wt1, wt2)

        hybrid_upper = state["hybrid"] + state["range_ema"] * float(self.config.hybrid_range_mult)
        hybrid_lower = state["hybrid"] - state["range_ema"] * float(self.config.hybrid_range_mult)
        hybrid_bull = (not self.config.use_hybrid_filter) or close > hybrid_upper
        hybrid_bear = (not self.config.use_hybrid_filter) or close < hybrid_lower

        k_top = state["keltner_ema"] + float(self.config.keltner_mult) * state["keltner_atr"]
        k_bot = state["keltner_ema"] - float(self.config.keltner_mult) * state["keltner_atr"]
        inside_keltner = (not self.config.use_keltner_filter) or (high < k_top and low > k_bot)

        if close >= open_:
            body_pct = abs(close - open_) / open_ * 100.0 if open_ > 0.0 else 999.0
        else:
            body_pct = abs(close - open_) / close * 100.0 if close > 0.0 else 999.0
        candle_height_ok = (not self.config.use_candle_height_filter) or (
            body_pct <= float(self.config.max_candle_body_pct)
        )

        stop_distance = state["atr"] * float(self.config.atr_stop_mult)
        take_profit_distance = stop_distance * float(self.config.risk_reward)
        ema = state["trend_ema"]
        tp_long = close + take_profit_distance
        tp_short = close - take_profit_distance
        tp_valid_long = (not self.config.use_ema_tp_filter) or not (close < ema < tp_long)
        tp_valid_short = (not self.config.use_ema_tp_filter) or not (tp_short < ema < close)

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            entry = self._average_entry_price()
            if entry is None or risk_exit(
                close=close,
                entry=entry,
                is_long=is_long,
                stop_distance=self._stop_distance or stop_distance,
                take_profit_distance=self._take_profit_distance or take_profit_distance,
            ):
                # Stop/target hit, or a net position without a strategy position record.
                self._reset_trade_state()
                self._latch_exit(True)
            return

        direction = entry_signal(
            ssl_cross_up=ssl_cross_up,
            ssl_cross_down=ssl_cross_down,
            wt_cross_up=wt_cross_up,
            wt_cross_down=wt_cross_down,
            hybrid_bull=hybrid_bull,
            hybrid_bear=hybrid_bear,
            candle_height_ok=candle_height_ok,
            inside_keltner=inside_keltner,
            tp_valid_long=tp_valid_long,
            tp_valid_short=tp_valid_short,
            allow_long=self.config.allow_long,
            allow_short=self.config.allow_short,
        )
        if direction == "LONG":
            self._enter(OrderSide.BUY, close, stop_distance, take_profit_distance)
        elif direction == "SHORT":
            self._enter(OrderSide.SELL, close, stop_distance, take_profit_distance)

    def _current_state(self) -> dict[str, float] | None:
        if not (
            self.sma_high.initialized
            and self.sma_low.initialized
            and self.hybrid_hma.initialized
            and self.range_ema.initialized
            and self.keltner_ema.initialized
            and self.keltner_atr.initialized
            and self.trend_ema.initialized
            and self.atr.initialized
            and self._tci is not None
            and len(self._wt1_history) == self.config.wt_signal_length
        ):
            return None
        if self._ssl_hlv < 0:
            ssl_up, ssl_down = self.sma_low.value, self.sma_high.value
        else:
            ssl_up, ssl_down = self.sma_high.value, self.sma_low.value
        wt2 = sum(self._wt1_history) / len(self._wt1_history)
        return {
            "ssl_up": float(ssl_up),
            "ssl_down": float(ssl_down),
            "wt1": float(self._tci),
            "wt2": float(wt2),
            "hybrid": float(self.hybrid_hma.value),
            "range_ema": float(self.range_ema.value),
            "keltner_ema": float(self.keltner_ema.value),
            "keltner_atr": float(self.keltner_atr.value),
            "trend_ema": float(self.trend_ema.value),
            "atr": float(self.atr.value),
        }

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        ap = (high + low + close) / 3.0
        true_range = high - low

        self.sma_high.update_raw(high)
        self.sma_low.update_raw(low)
        if self.sma_high.initialized and self.sma_low.initialized:
            self._ssl_hlv, _, _ = ssl_channel_levels(
                close=close,
                sma_high=self.sma_high.value,
                sma_low=self.sma_low.value,
                prev_hlv=self._ssl_hlv or 0,
            )

        self._esa = ema_next(self._esa, ap, self.config.wt_channel_length)
        self._d = ema_next(self._d, abs(ap - self._esa), self.config.wt_channel_length)
        ci = wave_trend_ci(ap=ap, esa=self._esa, d=self._d)
        self._tci = ema_next(self._tci, ci, self.config.wt_average_length)
        self._wt1_history.append(self._tci)

        self.hybrid_hma.update_raw(close)
        self.range_ema.update_raw(true_range)
        self.keltner_ema.update_raw(close)
        self.keltner_atr.update_raw(high, low, close)
        self.trend_ema.update_raw(close)
        self.atr.update_raw(high, low, close)

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _average_entry_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _enter(
        self,
        side: OrderSide,
        price: float,
        stop_distance: float,
        take_profit_distance: float,
    ) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._entry_price = price
        self._stop_distance = stop_distance
        self._take_profit_distance = take_profit_distance
        self.submit_order(order)

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _position_quantity(self, price: float):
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
                strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG, instrument_id=str(self.config.instrument_id),
            context={"target_notional": decision.target_notional,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _reset_trade_state(self) -> None:
        self._entry_price = 0.0
        self._stop_distance = 0.0
        self._take_profit_distance = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.sma_high.reset()
        self.sma_low.reset()
        self.hybrid_hma.reset()
        self.range_ema.reset()
        self.keltner_ema.reset()
        self.keltner_atr.reset()
        self.trend_ema.reset()
        self.atr.reset()
        self._ssl_hlv = 0
        self._esa = None
        self._d = None
        self._tci = None
        self._wt1_history.clear()
        self._reset_trade_state()
        self._exit_pending = False
