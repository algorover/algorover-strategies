from __future__ import annotations

import math
from collections import deque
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


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class _SuperSmoother:
    def __init__(self, length: int) -> None:
        pi = 2.0 * math.asin(1.0)
        alpha = math.exp(-math.sqrt(2.0) * pi / length)
        self._c2 = 2.0 * alpha * math.cos(math.sqrt(2.0) * pi / length)
        self._c3 = -alpha * alpha
        self._c1 = 1.0 - self._c2 - self._c3
        self._prev1: float | None = None
        self._prev2: float | None = None
        self.value = 0.0

    def update(self, src: float) -> float:
        prev1 = self._prev1 if self._prev1 is not None else src
        prev2 = self._prev2 if self._prev2 is not None else prev1
        self.value = self._c1 * src + self._c2 * prev1 + self._c3 * prev2
        self._prev2 = self._prev1
        self._prev1 = src
        return self.value


class _TrendFlex:
    def __init__(self, length: int, *, reflex: bool) -> None:
        self._length = length
        self._reflex = reflex
        self._smoother = _SuperSmoother(length)
        self._ss_hist: deque[float] = deque(maxlen=length + 1)
        self._ms = 0.0
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        ss = self._smoother.update(close)
        self._ss_hist.append(ss)
        if len(self._ss_hist) <= self._length:
            return None
        slope = (self._ss_hist[-1 - self._length] - self._ss_hist[-1]) / self._length
        total = 0.0
        current = self._ss_hist[-1]
        for lag in range(1, self._length + 1):
            lagged = self._ss_hist[-1 - lag]
            total += (current + lag * slope - lagged) if self._reflex else (current - lagged)
        total /= self._length
        self._ms = 0.04 * total * total + 0.96 * self._ms
        self.value = 0.0 if self._ms == 0.0 else total / math.sqrt(self._ms)
        return self.value


STRATEGY_SLUG = "eltrut-trendflex-donchian-bb-long"


class EltrutTrendflexDonchianBbLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    donchian_length: PositiveInt = 7
    trendflex_length: PositiveInt = 20
    bb_length: PositiveInt = 35
    bb_mult: PositiveFloat = 3.0
    stop_loss_pct: PositiveFloat = 3.0
    take_profit_pct: PositiveFloat = 9.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EltrutTrendflexDonchianBbLong(Strategy):
    """Trendflex-filtered Donchian breakouts with Bollinger gate and percent brackets.

    FMZ index 5474 (跨周期方向策略Eltrut-Turtle-Reversal-Strategy.md). Executable Pine
    enters ``strategy.long`` on both ``long`` and ``short`` signal branches; port is
    long-only on either filtered signal. Brackets at 3% stop / 9% take-profit from
    the signal close. Source ``period: 4h`` → ``4-HOUR-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. The source bracket is kept; when a long
    exists without brackets (restart) they are derived from the actual average
    entry. A bracket hit cancels open orders and closes reduce-only through a
    persistent latch until flat with nothing pending; no entry on that path.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, bracket fallback
    from the actual average entry, and exit latch.
    """

    def __init__(self, config: EltrutTrendflexDonchianBbLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._trendflex = _TrendFlex(int(config.trendflex_length), reflex=False)
        self._highs: deque[float] = deque(maxlen=int(config.donchian_length))
        self._lows: deque[float] = deque(maxlen=int(config.donchian_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._prev_close: float | None = None
        self._prev_hi7: float | None = None
        self._prev_lo7: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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
        long_sig = self._advance(bar, trade=True)
        in_position = self.portfolio.is_net_long(self.config.instrument_id) or (
            self.portfolio.is_net_short(self.config.instrument_id)
        )
        exit_hit = in_position and self._bracket_hit(
            high=bar.high.as_double(), low=bar.low.as_double(),
        )
        if self._exit_pending or exit_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if self._has_pending() or not long_sig or in_position:
            return
        self._enter(bar.close.as_double())

    def _advance(self, bar: Bar, *, trade: bool) -> bool:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        trndflx = self._trendflex.update(close)
        long_sig = False
        if (
            trade
            and trndflx is not None
            and len(self._highs) == self._highs.maxlen
            and len(self._lows) == self._lows.maxlen
            and len(self._closes) == self._closes.maxlen
            and self._prev_close is not None
            and self._prev_hi7 is not None
            and self._prev_lo7 is not None
        ):
            hi7 = max(self._highs)
            lo7 = min(self._lows)
            long_cond = _crossed_under(self._prev_close, self._prev_lo7, close, self._prev_lo7)
            short_cond = _crossed_over(self._prev_close, self._prev_hi7, close, self._prev_hi7)
            basis = sum(self._closes) / len(self._closes)
            variance = sum((x - basis) ** 2 for x in self._closes) / len(self._closes)
            dev = float(self.config.bb_mult) * math.sqrt(variance)
            long_filter1 = trndflx < 1.0
            short_filter1 = trndflx > -1.0
            long_filter2 = close > basis - dev
            short_filter2 = close < basis + dev
            long_branch = long_cond and long_filter1 and long_filter2
            short_branch = short_cond and short_filter1 and short_filter2
            long_sig = long_branch or short_branch
            self._prev_hi7 = hi7
            self._prev_lo7 = lo7
        elif len(self._highs) == self._highs.maxlen and len(self._lows) == self._lows.maxlen:
            self._prev_hi7 = max(self._highs)
            self._prev_lo7 = min(self._lows)
        self._prev_close = close
        return long_sig

    def _enter(self, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=qty,
            ),
        )
        self._set_brackets(price)

    def _set_brackets(self, price: float) -> None:
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        take_frac = float(self.config.take_profit_pct) / 100.0
        self._stop_price = price * (1.0 - stop_frac)
        self._take_profit_price = price * (1.0 + take_frac)

    def _bracket_hit(self, *, high: float, low: float) -> bool:
        if not self.portfolio.is_net_long(self.config.instrument_id):
            # A short net position is never opened by this long-only strategy.
            return True
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            positions = self.cache.positions_open(
                instrument_id=self.config.instrument_id, strategy_id=self.id,
            )
            if not positions or float(positions[0].avg_px_open) <= 0.0:
                # Net position without a strategy position record: exit rather than hold.
                return True
            self._set_brackets(float(positions[0].avg_px_open))
        return low <= self._stop_price or high >= self._take_profit_price

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until flat with nothing pending."""
        self._exit_pending = True
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._trendflex = _TrendFlex(int(self.config.trendflex_length), reflex=False)
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._prev_close = None
        self._prev_hi7 = None
        self._prev_lo7 = None
        self._clear_brackets()
        self._exit_pending = False
