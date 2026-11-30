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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "morning-star-ema-breakout-long"


@dataclass(frozen=True)
class OhlcBar:
    open: float
    high: float
    low: float
    close: float


def money_flow_index(typical: deque[float], volumes: deque[float], period: int) -> float | None:
    if len(typical) < period + 1 or len(volumes) < period + 1:
        return None
    pos = neg = 0.0
    typ = list(typical)[-(period + 1) :]
    vol = list(volumes)[-(period + 1) :]
    for i in range(1, len(typ)):
        raw = typ[i] * vol[i]
        if typ[i] > typ[i - 1]:
            pos += raw
        elif typ[i] < typ[i - 1]:
            neg += raw
    if neg <= 0.0:
        return 100.0 if pos > 0.0 else 50.0
    ratio = pos / neg
    return 100.0 - (100.0 / (1.0 + ratio))


def is_open_close_equal(open_: float, close: float, tolerance: float) -> bool:
    if open_ > close:
        return open_ < close * (1.0 + tolerance)
    if open_ < close:
        return open_ > close * (1.0 - tolerance)
    return True


def morning_doji_star(bars: list[OhlcBar], mds_tolerance: float) -> bool:
    if len(bars) < 3:
        return False
    c1, c2, c3 = bars[-3], bars[-2], bars[-1]
    r1 = c1.high - c1.low
    if r1 <= 0.0:
        return False
    candle1 = abs(c1.close - c1.open) / r1 > 0.6 and c1.close < c1.open
    # Pine binds ``and`` tighter than ``or``: red-doji OR (green-doji AND close cap).
    red_doji = c2.open > c2.close and c2.open < c2.close * (1.0 + mds_tolerance)
    green_doji = (
        c2.open < c2.close
        and c2.open > c2.close * (1.0 - mds_tolerance)
        and c2.close < c1.close + r1
    )
    candle2 = red_doji or green_doji
    candle3 = c3.close > c3.open and c3.close > c1.close + r1
    return candle1 and candle2 and candle3


class MorningStarEmaBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 45
    mds_tolerance: PositiveFloat = 0.0009
    doji_tolerance: PositiveFloat = 0.0005
    take_profit_pct: PositiveFloat = 9.0
    stop_lookback: PositiveInt = 75
    mfi_period: PositiveInt = 8
    mfi_exit_level: PositiveFloat = 90.0
    trail_threshold_pct: PositiveFloat = 1.0
    trail_offset_pct: PositiveFloat = 0.5
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MorningStarEmaBreakoutLong(Strategy):
    """Morning doji star / doji long above EMA with bracket and MFI exit.

    FMZ index 4720 (晨星K线突破策略Morning-Star-Breakout-Strategy.md).
    Executable Pine: doji or morning-doji-star above ``ema(60)`` opens long;
    ``strategy.exit`` uses rolling lowest-low stop, 9% take-profit, trailing stop,
    and ``ta.crossover(mfi, 90)`` flat exit. Source ``period: 45m`` unsupported on
    Binance → ``1-HOUR-LAST-EXTERNAL``; EMA/stop/MFI lengths rescaled 45/60.
    Max-loss filter defaults off and is omitted.
    2026-08-19 review: candle2 matches Pine ``and``/``or`` precedence (red doji uncapped).

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the 0.30
    account-balance notional fraction). The source rolling lowest-low stop, take-profit
    and trailing stop are kept; when the exit state is missing (restart) they are rebuilt
    from the actual average entry, and a net position without a strategy position record
    is closed. Bracket exits latch (cancel orders, reduce-only close) until flat.
    """

    def __init__(self, config: MorningStarEmaBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._bars: deque[OhlcBar] = deque(maxlen=max(int(config.stop_lookback), 3))
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._typical: deque[float] = deque(maxlen=int(config.mfi_period) + 2)
        self._volumes: deque[float] = deque(maxlen=int(config.mfi_period) + 2)
        self._prev_mfi: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0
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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        mfi_exit = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        risk_hit = (
            is_long
            and not self._exit_pending
            and self._risk_exit_hit(high=high, low=low, close=close)
        )
        if risk_hit:
            self._clear_exits()
        if self._exit_pending or risk_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if is_long and mfi_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._clear_exits()
            is_long = False
        entry_sig = self._pattern_entry(close=close)
        if self._has_pending() or not entry_sig or is_long:
            return
        self._enter(close)

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        open_ = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        typical = (high + low + close) / 3.0

        self._ema.update_raw(close)
        self._bars.append(OhlcBar(open=open_, high=high, low=low, close=close))
        self._lows.append(low)
        self._typical.append(typical)
        self._volumes.append(volume)

        mfi = money_flow_index(self._typical, self._volumes, int(self.config.mfi_period))
        mfi_exit = False
        if trade and mfi is not None and self._prev_mfi is not None:
            mfi_exit = self._prev_mfi < float(self.config.mfi_exit_level) <= mfi
        if mfi is not None:
            self._prev_mfi = mfi
        return mfi_exit

    def _pattern_entry(self, *, close: float) -> bool:
        if not self._ema.initialized:
            return False
        ema_val = float(self._ema.value)
        if close <= ema_val:
            return False
        open_ = self._bars[-1].open if self._bars else close
        doji = is_open_close_equal(open_, close, float(self.config.doji_tolerance))
        mds = morning_doji_star(list(self._bars), float(self.config.mds_tolerance))
        return doji or mds

    def _set_exits(self, *, entry: float) -> None:
        tp = float(self.config.take_profit_pct) / 100.0
        self._take_profit_price = entry * (1.0 + tp)
        self._stop_price = min(self._lows) if self._lows else entry * 0.98
        self._trail_active = False
        self._peak_price = entry

    def _refresh_exits(self, *, high: float, low: float, close: float) -> None:
        if self._lows:
            self._stop_price = min(self._lows)
        self._peak_price = max(self._peak_price, high)
        entry = self._average_entry()
        if entry is None:
            return
        threshold = entry * (1.0 + float(self.config.trail_threshold_pct) / 100.0)
        if close >= threshold:
            self._trail_active = True
        if self._trail_active:
            offset = close * float(self.config.trail_offset_pct) / 100.0
            trail_stop = self._peak_price - offset
            self._stop_price = max(self._stop_price, trail_stop)

    def _exit_hit(self, *, high: float, low: float) -> bool:
        if self._take_profit_price <= 0.0:
            return False
        return high >= self._take_profit_price or low <= self._stop_price

    def _clear_exits(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_active = False
        self._peak_price = 0.0

    def _risk_exit_hit(self, *, high: float, low: float, close: float) -> bool:
        """Source stop/target/trail; rebuilt from the actual average entry when missing."""
        entry = self._average_entry()
        if entry is None or entry <= 0.0:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        if self._take_profit_price <= 0.0:
            self._set_exits(entry=entry)
        self._refresh_exits(high=high, low=low, close=close)
        return self._exit_hit(high=high, low=low)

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

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=OrderSide.BUY,
                    quantity=quantity,
                ),
            )
            self._set_exits(entry=price)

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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._bars.clear()
        self._lows.clear()
        self._typical.clear()
        self._volumes.clear()
        self._prev_mfi = None
        self._clear_exits()
        self._exit_pending = False
