from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "nine-candle-pattern-long-close"


@dataclass(frozen=True)
class _Ohlc:
    o: float
    h: float
    l: float
    c: float


def _at(bars: deque[_Ohlc], lag: int) -> _Ohlc:
    return bars[-1 - lag]


def _patterns(bars: deque[_Ohlc], cfg: NineCandlePatternLongCloseConfig) -> tuple[bool, bool]:
    """OR of Pine buy/sell pattern groups. Needs 4 bars (uses [3])."""
    b0 = _at(bars, 0)
    b1 = _at(bars, 1)
    b2 = _at(bars, 2)
    b3 = _at(bars, 3)
    o, h, l, c = b0.o, b0.h, b0.l, b0.c

    gravestone_bull = (
        (c - o) > 0
        and ((h - c) / 8) > (c - o)
        and ((h - c) / 5) > (o - l)
        and cfg.gravestone_dragonfly
    )
    gravestone_bear = (
        (o - c) > 0
        and ((h - o) / 8) > (o - c)
        and ((h - o) / 5) > (c - l)
        and cfg.gravestone_dragonfly
    )
    dragonfly_bull = (
        (c - o) > 0
        and ((o - l) / 8) > (c - o)
        and ((o - l) / 5) > (h - c)
        and cfg.gravestone_dragonfly
    )
    dragonfly_bear = (
        (o - c) > 0
        and ((c - l) / 8) > (o - c)
        and ((c - l) / 5) > (h - o)
        and cfg.gravestone_dragonfly
    )
    three_black_crows = (
        b2.l < b3.l
        and b1.l < b2.l
        and l < b1.l
        and b2.h < b3.h
        and b1.h < b2.h
        and h < b1.h
        and (b3.c - b3.o) > 0
        and (b2.o - b2.c) > 0
        and (b1.o - b1.c) > 0
        and (o - c) > 0
        and (o - c) > (c - l)
        and (o - c) > (h - o)
        and (b1.o - b1.c) > (b1.c - b1.l)
        and (b1.o - b1.c) > (b1.h - b1.o)
        and (b2.o - b2.c) > (b2.c - b2.l)
        and (b2.o - b2.c) > (b2.h - b2.o)
        and cfg.three_crows_soldiers
    )
    three_white_soldiers = (
        b2.h > b3.h
        and b1.h > b2.h
        and h > b1.h
        and b2.l > b3.l
        and b1.l > b2.l
        and l > b1.l
        and (b3.o - b3.c) > 0
        and (b2.c - b2.o) > 0
        and (b1.c - b1.o) > 0
        and (c - o) > 0
        and (c - o) > (o - l)
        and (c - o) > (h - c)
        and (b1.c - b1.o) > (b1.o - b1.l)
        and (b1.c - b1.o) > (b1.h - b1.c)
        and (b2.c - b2.o) > (b2.o - b2.l)
        and (b2.c - b2.o) > (b2.h - b2.c)
        and cfg.three_crows_soldiers
    )
    three_line_strike_up = (
        (c - o) > 0
        and (b1.o - b1.c) > 0
        and (b2.o - b2.c) > 0
        and (b3.o - b3.c) > 0
        and o < b1.c
        and b1.l < b2.l
        and b2.l < b3.l
        and h > b3.h
        and l < b1.l
        and cfg.three_line_strike
    )
    three_line_strike_down = (
        (o - c) > 0
        and (b1.c - b1.o) > 0
        and (b2.c - b2.o) > 0
        and (b3.c - b3.o) > 0
        and o > b1.c
        and b1.h > b2.h
        and b2.h > b3.h
        and l < b3.l
        and h > b1.h
        and cfg.three_line_strike
    )
    piercing_up = (
        (b1.o - b1.c) > 0
        and (c - o) > 0
        and (b1.o - b1.c) > (b1.h - b1.o)
        and (b1.o - b1.c) > (b1.c - b1.l)
        and (c - o) > (h - c)
        and (c - o) > (o - l)
        and o < b1.c
        and ((b1.o + b1.c) / 2) < c
        and ((c - o) / 2) > (h - c)
        and c < b1.o
        and (h < b1.h or l > b1.l)
        and cfg.piercing_dark_cloud
    )
    dark_cloud = (
        (b1.c - b1.o) > 0
        and (o - c) > 0
        and (b1.c - b1.o) > (b1.h - b1.c)
        and (b1.c - b1.o) > (b1.o - b1.l)
        and (o - c) > (h - o)
        and (o - c) > (c - l)
        and o > b1.c
        and ((b1.o + b1.c) / 2) > c
        and ((o - c) / 2) > (c - l)
        and c > b1.o
        and (h < b1.h or l > b1.l)
        and cfg.piercing_dark_cloud
    )
    morning_star_1 = (
        (b2.o - b2.c) > 0
        and (c - o) > 0
        and (b1.o - b1.c) >= 0
        and (b2.o - b2.c) > (b2.h - b2.o)
        and (b2.o - b2.c) > (b2.c - b2.l)
        and (c - o) > (h - c)
        and (c - o) > (o - l)
        and (c - o) > (b1.o - b1.c)
        and (b2.o - b2.c) > (b1.o - b1.c)
        and b1.o < b2.c
        and b1.o < o
        and b1.o != b1.c
        and cfg.morning_star
    )
    morning_star_2 = (
        (b2.o - b2.c) > 0
        and (c - o) > 0
        and (b1.c - b1.o) >= 0
        and (b2.o - b2.c) > (b2.h - b2.o)
        and (b2.o - b2.c) > (b2.c - b2.l)
        and (c - o) > (h - c)
        and (c - o) > (o - l)
        and (c - o) > (b1.c - b1.o)
        and (b2.o - b2.c) > (b1.c - b1.o)
        and b1.c < b2.c
        and b1.c < o
        and b1.o != b1.c
        and cfg.morning_star
    )
    evening_star_1 = (
        (b2.c - b2.o) > 0
        and (o - c) > 0
        and (b1.c - b1.o) >= 0
        and (b2.c - b2.o) > (b2.h - b2.c)
        and (b2.c - b2.o) > (b2.o - b2.l)
        and (o - c) > (h - o)
        and (o - c) > (c - l)
        and (o - c) > (b1.c - b1.o)
        and (b2.c - b2.o) > (b1.c - b1.o)
        and b1.o > b2.c
        and b1.o > o
        and cfg.evening_star
    )
    evening_star_2 = (
        (b2.c - b2.o) > 0
        and (o - c) > 0
        and (b1.o - b1.c) >= 0
        and (b2.c - b2.o) > (b2.h - b2.c)
        and (b2.c - b2.o) > (b2.o - b2.l)
        and (o - c) > (h - o)
        and (o - c) > (c - l)
        and (o - c) > (b1.o - b1.c)
        and (b2.c - b2.o) > (b1.o - b1.c)
        and b1.c > b2.c
        and b1.c > o
        and b1.c != b1.o
        and cfg.evening_star
    )
    bullish_engulfing = (
        (b1.o - b1.c) > 0
        and (c - o) > 0
        and h > b1.h
        and l < b1.l
        and (c - o) > (b1.o - b1.c)
        and (c - o) > (h - c)
        and (c - o) > (o - l)
        and cfg.engulfing
    )
    bearish_engulfing = (
        (b1.c - b1.o) > 0
        and (o - c) > 0
        and h > b1.h
        and l < b1.l
        and (o - c) > (b1.c - b1.o)
        and (o - c) > (h - o)
        and (o - c) > (c - l)
        and cfg.engulfing
    )
    hammer_bull = (
        (c - o) > 0
        and ((c - o) / 3) > (h - c)
        and ((o - l) / 2) > (c - o)
        and (c - o) > ((o - l) / 8)
        and cfg.hammer
    )
    hammer_bear = (
        (o - c) > 0
        and ((o - c) / 3) > (h - o)
        and ((c - l) / 2) > (o - c)
        and (o - c) > ((c - l) / 8)
        and cfg.hammer
    )
    falling_star_bull = (
        (c - o) > 0
        and ((c - o) / 3) > (o - l)
        and ((h - c) / 2) > (c - o)
        and (c - o) > ((h - c) / 8)
        and cfg.falling_star
    )
    falling_star_bear = (
        (o - c) > 0
        and ((o - c) / 3) > (c - l)
        and ((h - o) / 2) > (o - c)
        and (o - c) > ((h - o) / 8)
        and cfg.falling_star
    )

    buy = (
        (dragonfly_bear and cfg.gravestone_dragonfly)
        or (dragonfly_bull and cfg.gravestone_dragonfly)
        or (three_white_soldiers and cfg.three_crows_soldiers)
        or (three_line_strike_up and cfg.three_line_strike)
        or (piercing_up and cfg.piercing_dark_cloud)
        or (morning_star_1 and cfg.morning_star)
        or (morning_star_2 and cfg.morning_star)
        or (bullish_engulfing and cfg.engulfing)
        or (hammer_bull and cfg.hammer)
        or (hammer_bear and cfg.hammer)
    )
    sell = (
        (gravestone_bear and cfg.gravestone_dragonfly)
        or (gravestone_bull and cfg.gravestone_dragonfly)
        or (three_black_crows and cfg.three_crows_soldiers)
        or (three_line_strike_down and cfg.three_line_strike)
        or (dark_cloud and cfg.piercing_dark_cloud)
        or (evening_star_1 and cfg.evening_star)
        or (evening_star_2 and cfg.evening_star)
        or (bearish_engulfing and cfg.engulfing)
        or (falling_star_bull and cfg.falling_star)
        or (falling_star_bear and cfg.falling_star)
    )
    return buy, sell


class NineCandlePatternLongCloseConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    gravestone_dragonfly: bool = True
    three_crows_soldiers: bool = True
    three_line_strike: bool = True
    piercing_dark_cloud: bool = True
    morning_star: bool = True
    evening_star: bool = True
    engulfing: bool = True
    hammer: bool = True
    falling_star: bool = True
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class NineCandlePatternLongClose(Strategy):
    """Nine candlestick pattern groups: long entry, close on bearish pattern.

    FMZ index 4570 (形态K线交易策略Candlestick-Patterns-Trading-Strategy.md).
    Pine ``strategy.entry("long")`` on OR of dragonfly / three white soldiers /
    three-line-strike up / piercing / morning star / engulfing / hammer;
    ``strategy.close("long")`` on gravestone / three black crows / three-line-strike
    down / dark cloud / evening star / bearish engulfing / falling star.
    Regular doji plot shapes are not wired to entries. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. ``order_fraction`` replaces ``floor(equity/close)``.

    Changelog 2026-08-19: initial port.

    Strategy Refactor V3: every opening order goes through the shared managed capital-
    fraction decision with the Runtime exposure snapshot (replacing the account-balance
    ``notional_fraction``). The source exits only on bearish patterns, so ``stop_loss_pct``
    closes the long when a completed bar low breaches that distance from the actual average
    entry (also after a restart); a net position without a strategy position record is
    closed. Risk exits latch until flat with nothing pending.
    """

    def __init__(self, config: NineCandlePatternLongCloseConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._bars: deque[_Ohlc] = deque(maxlen=4)
        self._exit_pending = False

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
        buy, sell = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = is_long and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if self._has_pending():
            return
        close = bar.close.as_double()
        if buy and not is_long:
            self._enter(OrderSide.BUY, close)
            is_long = True
        if sell and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._bars.append(
            _Ohlc(
                o=bar.open.as_double(),
                h=bar.high.as_double(),
                l=bar.low.as_double(),
                c=bar.close.as_double(),
            )
        )
        if len(self._bars) < 4:
            return False, False
        if not trade:
            return False, False
        return _patterns(self._bars, self.config)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float):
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

    def _risk_exit_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._bars.clear()
        self._exit_pending = False
