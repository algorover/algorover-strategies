from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "tv-v-pattern-misu-cf697"


def ema_next(prev: float | None, value: float, period: int) -> float:
    if prev is None:
        return value
    alpha = 2.0 / (period + 1.0)
    return alpha * value + (1.0 - alpha) * prev


def crossover(prev_lhs: float | None, lhs: float, prev_rhs: float | None, rhs: float) -> bool:
    return prev_lhs is not None and prev_rhs is not None and prev_lhs <= prev_rhs and lhs > rhs


def crossunder(prev_lhs: float | None, lhs: float, prev_rhs: float | None, rhs: float) -> bool:
    return prev_lhs is not None and prev_rhs is not None and prev_lhs >= prev_rhs and lhs < rhs


def high_low_from_nb_candles(
    bars: deque[tuple[float, float, float, float]],
    is_long: bool,
    nb_candles: int,
) -> tuple[float, int]:
    """Mirror fontilab.getHighLowFromNbCandles over recent OHLC rows."""
    if len(bars) < 2:
        return (bars[-1][2 if is_long else 1] if bars else 0.0, 0)
    limit = min(len(bars) - 1, nb_candles + 10)
    best = bars[-1][2] if is_long else bars[-1][1]
    best_idx = 0
    for offset in range(1, limit + 1):
        row = bars[-1 - offset]
        low, high = row[2], row[1]
        if is_long:
            if low < best:
                best = low
                best_idx = offset
        elif high > best:
            best = high
            best_idx = offset
    return best, best_idx


@dataclass
class _DeviationPivotState:
    deviation_mult: float
    depth: int
    high_p: float = 0.0
    low_p: float = 0.0
    mid_p: float = 0.0
    is_high_last: bool = False
    _direction: int = 1
    _extreme: float = 0.0
    _tr_values: deque[float] = None  # type: ignore[assignment]
    _atr: float | None = None
    _initialized: bool = False

    def __post_init__(self) -> None:
        self._tr_values = deque(maxlen=self.depth)

    def _true_range(self, high: float, low: float, prev_close: float | None) -> float:
        if prev_close is None:
            return high - low
        return max(high - low, abs(high - prev_close), abs(low - prev_close))

    def update(self, high: float, low: float, close: float, prev_close: float | None) -> None:
        tr = self._true_range(high, low, prev_close)
        self._tr_values.append(tr)
        if len(self._tr_values) == self.depth:
            self._atr = sum(self._tr_values) / float(self.depth)
        if not self._initialized:
            self._extreme = high
            self._direction = 1
            self.high_p = high
            self.low_p = low
            self.mid_p = (high + low) / 2.0
            self._initialized = True
            return
        threshold = (self._atr or (high - low)) * self.deviation_mult
        if threshold <= 0.0:
            threshold = close * 0.01
        if self._direction > 0:
            if high >= self._extreme:
                self._extreme = high
            if close < self._extreme - threshold and len(self._tr_values) >= self.depth:
                self.high_p = self._extreme
                self.is_high_last = True
                self.mid_p = (self.high_p + self.low_p) / 2.0 if self.low_p > 0 else self.high_p
                self._direction = -1
                self._extreme = low
        else:
            if low <= self._extreme:
                self._extreme = low
            if close > self._extreme + threshold and len(self._tr_values) >= self.depth:
                self.low_p = self._extreme
                self.is_high_last = False
                self.mid_p = (self.high_p + self.low_p) / 2.0 if self.high_p > 0 else self.low_p
                self._direction = 1
                self._extreme = high


@dataclass
class VPatternBarState:
    is_vbottom: bool = False
    is_vtop: bool = False


class VPatternSignalEngine:
    """Simplified deviation-pivot V pattern detector (fontilab-free)."""

    def __init__(
        self,
        *,
        deviation_mult: float = 3.1,
        depth: int = 8,
        body_avg_length: int = 9,
        first_breakout_factor: float = 0.2,
        conf_breakout_factor: float = 1.2,
        max_bars_valid: int = 11,
        confirmation_type: str = "Mid Pivot",
    ) -> None:
        self.pivots = _DeviationPivotState(deviation_mult=deviation_mult, depth=depth)
        self.body_avg_length = body_avg_length
        self.first_breakout_factor = first_breakout_factor
        self.conf_breakout_factor = conf_breakout_factor
        self.max_bars_valid = max_bars_valid
        self.confirmation_type = confirmation_type
        self._bars: deque[tuple[float, float, float, float]] = deque(maxlen=512)
        self._body_ema: float | None = None
        self._prev_close: float | None = None
        self._is_vbottom_pot = False
        self._is_vtop_pot = False
        self._l_low_vbot_pot = 0.0
        self._l_high_vtop_pot = 0.0
        self._nb_bar_lvbot_pot = 0
        self._nb_bar_lvtop_pot = 0
        self._break_level_vbot_pot = 0.0
        self._break_level_vtop_pot = 0.0

    def _body(self, open_: float, close: float) -> float:
        return abs(close - open_)

    def _confirmation_level(self, *, is_vtop: bool) -> float:
        high_p = self.pivots.high_p
        low_p = self.pivots.low_p
        mid_p = self.pivots.mid_p
        match self.confirmation_type:
            case "No Confirmation":
                return high_p if is_vtop else low_p
            case "Opposit Pivot":
                return low_p if is_vtop else high_p
            case "At First Break":
                return (
                    self._break_level_vtop_pot if is_vtop else self._break_level_vbot_pot
                )
            case _:
                return mid_p

    def update(
        self,
        *,
        open_: float,
        high: float,
        low: float,
        close: float,
    ) -> VPatternBarState:
        prev_close = self._prev_close
        self.pivots.update(high, low, close, prev_close)
        self._bars.append((open_, high, low, close))
        body = self._body(open_, close)
        self._body_ema = ema_next(self._body_ema, body, self.body_avg_length)
        body_avg = self._body_ema or body
        low_p = self.pivots.low_p
        high_p = self.pivots.high_p

        break_above_low_p = crossover(
            prev_close,
            close,
            low_p if prev_close is not None else None,
            low_p,
        ) and body > body_avg * self.first_breakout_factor
        break_under_high_p = crossunder(
            prev_close,
            close,
            high_p if prev_close is not None else None,
            high_p,
        ) and body > body_avg * self.first_breakout_factor

        if break_under_low := crossunder(prev_close, close, low_p, low_p):
            self._break_level_vbot_pot = low_p
        if break_above_high := crossover(prev_close, close, high_p, high_p):
            self._break_level_vtop_pot = high_p
        _ = break_under_low, break_above_high

        if break_above_low_p:
            last_low, _ = high_low_from_nb_candles(self._bars, True, 10)
            self._is_vbottom_pot = True
            self._l_low_vbot_pot = last_low
        elif break_under_high_p:
            last_high, _ = high_low_from_nb_candles(self._bars, False, 10)
            self._is_vtop_pot = True
            self._l_high_vtop_pot = last_high

        is_break_bar_avg = (
            body > body_avg * self.conf_breakout_factor
            if self.confirmation_type != "No Confirmation"
            else True
        )
        v_bot_conf = self._confirmation_level(is_vtop=False)
        is_vbottom = self._is_vbottom_pot and crossover(
            prev_close,
            close,
            v_bot_conf if prev_close is not None else None,
            v_bot_conf,
        ) and is_break_bar_avg

        if self._is_vbottom_pot:
            if (
                not is_vbottom
                and low >= self._l_low_vbot_pot
                and self._nb_bar_lvbot_pot <= self.max_bars_valid
            ):
                self._nb_bar_lvbot_pot += 1
            else:
                self._is_vbottom_pot = False
                self._nb_bar_lvbot_pot = 0

        v_top_conf = self._confirmation_level(is_vtop=True)
        is_vtop = self._is_vtop_pot and crossunder(
            prev_close,
            close,
            v_top_conf if prev_close is not None else None,
            v_top_conf,
        ) and is_break_bar_avg

        if self._is_vtop_pot:
            if (
                not is_vtop
                and high <= self._l_high_vtop_pot
                and self._nb_bar_lvtop_pot <= self.max_bars_valid
            ):
                self._nb_bar_lvtop_pot += 1
            else:
                self._is_vtop_pot = False
                self._nb_bar_lvtop_pot = 0

        self._prev_close = close
        return VPatternBarState(is_vbottom=is_vbottom, is_vtop=is_vtop)


class TvVPatternMisuCf697Config(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    deviation_mult: PositiveFloat = 3.1
    pivot_depth: PositiveInt = 8
    body_avg_length: PositiveInt = 9
    first_breakout_factor: PositiveFloat = 0.2
    conf_breakout_factor: PositiveFloat = 1.2
    max_bars_valid: PositiveInt = 11
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class TvVPatternMisuCf697Strategy(Strategy):
    """V-bottom and V-top reversal entries from deviation pivots.

    Pine strategy entries are commented in the source; this port activates long on
    confirmed V bottoms and short on confirmed V tops. Deviation pivots use a simplified
    local ATR-threshold model instead of the Fontiramisu fontilab library.
    """

    def __init__(self, config: TvVPatternMisuCf697Config) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.engine = VPatternSignalEngine(
            deviation_mult=float(config.deviation_mult),
            depth=int(config.pivot_depth),
            body_avg_length=int(config.body_avg_length),
            first_breakout_factor=float(config.first_breakout_factor),
            conf_breakout_factor=float(config.conf_breakout_factor),
            max_bars_valid=int(config.max_bars_valid),
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=int(self.config.warmup_days)),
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
        buy = state.is_vbottom
        sell = state.is_vtop
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        if self._exit_pending or in_position and self._stop_hit(bar, is_long=is_long):
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if (is_long and sell) or (is_short and buy):
            self.close_all_positions(iid, reduce_only=True)
            return
        if in_position or self._has_pending():
            return
        if buy:
            self._enter(bar.close.as_double(), OrderSide.BUY)
        elif sell:
            self._enter(bar.close.as_double(), OrderSide.SELL)

    def _advance(self, bar: Bar, *, trade: bool) -> VPatternBarState | None:
        state = self.engine.update(
            open_=bar.open.as_double(),
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
        )
        if not trade:
            return None
        if self.engine._body_ema is None:  # noqa: SLF001
            return None
        return state

    def _stop_hit(self, bar: Bar, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        close = bar.close.as_double()
        if is_long:
            return close * 100.0 <= entry * (100.0 - pct)
        return close * 100.0 >= entry * (100.0 + pct)

    def _latch_exit(self, in_position: bool) -> bool:
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _has_pending(self) -> bool:
        iid = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=iid, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=iid, strategy_id=self.id)
        )

    def _enter(self, price: float, side: OrderSide) -> None:
        assert self.instrument is not None
        try:
            c = self.config
            snapshot = account_exposure_snapshot(
                self.portfolio,
                self.cache,
                [c.instrument_id],
                fallback_price=price,
            )
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.engine = VPatternSignalEngine(
            deviation_mult=float(self.config.deviation_mult),
            depth=int(self.config.pivot_depth),
            body_avg_length=int(self.config.body_avg_length),
            first_breakout_factor=float(self.config.first_breakout_factor),
            conf_breakout_factor=float(self.config.conf_breakout_factor),
            max_bars_valid=int(self.config.max_bars_valid),
        )
        self._exit_pending = False
