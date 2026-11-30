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

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection

STRATEGY_SLUG = "mtf-fractal-abcd-fibo-long"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def _fractal_up(highs: deque[float]) -> tuple[bool, float]:
    if len(highs) < 5:
        return False, 0.0
    series = list(highs)[-5:]
    h0, h1, h2, h3, h4 = series[4], series[3], series[2], series[1], series[0]
    if h2 > h1 and h2 > h0 and h2 > h3 and h2 > h4:
        return True, h2
    return False, 0.0


def _fractal_down(lows: deque[float]) -> tuple[bool, float]:
    if len(lows) < 5:
        return False, 0.0
    series = list(lows)[-5:]
    l0, l1, l2, l3, l4 = series[4], series[3], series[2], series[1], series[0]
    if l2 < l1 and l2 < l0 and l2 < l3 and l2 < l4:
        return True, l2
    return False, 0.0


class MtfFractalAbcdFiboLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    older_bar_spec: str = "5-MINUTE-LAST-EXTERNAL"
    oldest_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    pivot_bar_spec: str = "15-MINUTE-LAST-EXTERNAL"
    sma_period: PositiveInt = 89
    sma_enabled: bool = True
    trade_in_grey: bool = False
    pips_buy_stop: int = 0
    pips_sell_stop: int = 0
    stop_loss_pct: PositiveFloat = 3.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MtfFractalAbcdFiboLong(Strategy):
    """Multi-TF fractal ABCD long with Fibonacci pivot take-profit.

    FMZ index 3184 (Double-Filtering-High-Frequency-Quantitative-Trading-Strategy.md).
    1m signal bars with 5m/15m fractal priority filters, ABCD channel state machine,
    SMA89 filter, Fibonacci pivot take-profit and fractal stop. Executable Pine is
    long-only (short block commented). Stop entry approximated as market when
    close < long order level. Source ``period: 1m`` → ``1-MINUTE-LAST-EXTERNAL``;
    olderTF 5m, oldestTF/pivotTF 15m from Pine 1m ladder.

    Changelog 2026-09-26 (Strategy Refactor V3): openings use the shared capital-fraction
    decision with the Runtime exposure snapshot (replacing the balance notional_fraction).
    The fractal/recent-low stop moves with new lows, so ``stop_loss_pct`` from the actual
    average fill (``avg_px_open``) is added as a loss bound (also after a restart). All
    exits latch reduce-only closes until actually flat with nothing pending; a long without
    a strategy position record, or an unexpected short, is closed.
    """

    def __init__(self, config: MtfFractalAbcdFiboLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.older_bar_type = _derive_bar_type(config.instrument_id, config.older_bar_spec)
        self.oldest_bar_type = _derive_bar_type(config.instrument_id, config.oldest_bar_spec)
        self.pivot_bar_type = _derive_bar_type(config.instrument_id, config.pivot_bar_spec)
        self._sma = SimpleMovingAverage(config.sma_period)
        self._signal_highs: deque[float] = deque(maxlen=8)
        self._signal_lows: deque[float] = deque(maxlen=8)
        self._older_highs: deque[float] = deque(maxlen=8)
        self._older_lows: deque[float] = deque(maxlen=8)
        self._oldest_highs: deque[float] = deque(maxlen=8)
        self._oldest_lows: deque[float] = deque(maxlen=8)
        self._recent_lows: deque[float] = deque(maxlen=3)
        self._uw = 0.0
        self._dw = 0.0
        self._ud = 0.0
        self._dd = 0.0
        self._up = 0.0
        self._down = 0.0
        self._weekly_long_priority = False
        self._daily_long_priority = False
        self._aa = 0.0
        self._bb = 0.0
        self._cc = 0.0
        self._d_state = 0
        self._d_history: deque[int] = deque(maxlen=4)
        self._prev_bb = 0.0
        self._prev_low = 0.0
        self._long_order = 0.0
        self._long_take = 0.0
        self._long_tp = 0.0
        self._pivot_levels: tuple[float, float, float, float, float, float, float] | None = None
        self._prev_pivot_hlc: tuple[float, float, float] | None = None
        self._was_long = False
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        for bar_type in (
            self.signal_bar_type,
            self.older_bar_type,
            self.oldest_bar_type,
            self.pivot_bar_type,
        ):
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._on_signal_bar(data, trade=False)
        elif data.bar_type == self.older_bar_type:
            self._on_older_bar(data)
        elif data.bar_type == self.oldest_bar_type:
            self._on_oldest_bar(data)
        elif data.bar_type == self.pivot_bar_type:
            self._on_pivot_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.older_bar_type:
            self._on_older_bar(bar)
            return
        if bar.bar_type == self.oldest_bar_type:
            self._on_oldest_bar(bar)
            return
        if bar.bar_type == self.pivot_bar_type:
            self._on_pivot_bar(bar)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._on_signal_bar(bar, trade=True)

    def _on_older_bar(self, bar: Bar) -> None:
        self._older_highs.append(bar.high.as_double())
        self._older_lows.append(bar.low.as_double())
        up, level = _fractal_up(self._older_highs)
        if up:
            self._ud = level
        down, level = _fractal_down(self._older_lows)
        if down:
            self._dd = level

    def _on_oldest_bar(self, bar: Bar) -> None:
        self._oldest_highs.append(bar.high.as_double())
        self._oldest_lows.append(bar.low.as_double())
        up, level = _fractal_up(self._oldest_highs)
        if up:
            self._uw = level
        down, level = _fractal_down(self._oldest_lows)
        if down:
            self._dw = level

    def _on_pivot_bar(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        if self._prev_pivot_hlc is not None:
            ph, pl, pc = self._prev_pivot_hlc
            pp = (ph + pl + pc) / 3.0
            span = ph - pl
            self._pivot_levels = (
                pp + 1.0 * span,
                pp + 0.618 * span,
                pp + 0.382 * span,
                pp,
                pp - 0.382 * span,
                pp - 0.618 * span,
                pp - 1.0 * span,
            )
        self._prev_pivot_hlc = (high, low, close)

    def _on_signal_bar(self, bar: Bar, *, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._sma.update_raw(close)
        self._signal_highs.append(high)
        self._signal_lows.append(low)
        self._recent_lows.append(low)

        up_fractal, up_level = _fractal_up(self._signal_highs)
        down_fractal, down_level = _fractal_down(self._signal_lows)

        if up_fractal:
            self._up = up_level
        if down_fractal:
            self._down = down_level

        if self._uw > 0.0 and close > self._uw:
            self._weekly_long_priority = True
        elif self._dw > 0.0 and close < self._dw:
            self._weekly_long_priority = False

        if self._ud > 0.0 and close > self._ud:
            self._daily_long_priority = True
        elif self._dd > 0.0 and close < self._dd:
            self._daily_long_priority = False

        sma_ok = not self.config.sma_enabled or (
            self._sma.initialized and close > float(self._sma.value)
        )
        sma_short = not self.config.sma_enabled or (
            self._sma.initialized and close < float(self._sma.value)
        )
        long_condition = self._weekly_long_priority and self._daily_long_priority and sma_ok
        short_condition = (
            not self._weekly_long_priority
            and not self._daily_long_priority
            and sma_short
        )

        prev_aa = self._aa
        prev_d = self._d_state
        prev_d_hist = list(self._d_history)

        if self._aa == 0.0 and up_fractal:
            self._aa = self._up
        if (
            (prev_aa != 0.0 and self._bb == 0.0 and down_fractal)
            or (
                prev_aa != 0.0
                and self._bb != 0.0
                and self._d_state == 2
                and down_fractal
            )
        ):
            self._bb = self._down
            self._d_state = 1
        if self._bb != 0.0 and self._d_state == 1 and self._prev_low >= self._bb and low < self._bb:
            self._d_state = 2
        if self._aa != 0.0 and self._bb != 0.0:
            recent_d = prev_d_hist[-3:] if len(prev_d_hist) >= 3 else prev_d_hist
            d_was_one = prev_d == 1 or (len(recent_d) >= 1 and recent_d[-1] == 1)
            d_was_one = d_was_one or (len(recent_d) >= 2 and recent_d[-2] == 1)
            d_was_one = d_was_one or (len(recent_d) >= 3 and recent_d[-3] == 1)
            if self._d_state == 2 and d_was_one and up_fractal:
                self._cc = self._up
            elif self._d_state == 1 and up_fractal:
                self._cc = self._up

        step = float(self.instrument.price_increment) if self.instrument else 0.01
        pips_buy = float(self.config.pips_buy_stop) * step
        pips_sell = float(self.config.pips_sell_stop) * step
        reset_channel = (
            (self._aa != 0.0 and high > self._aa)
            or (
                self._long_order != 0.0
                and high > self._long_order + pips_buy
            )
            or (
                short_condition if self.config.trade_in_grey else not long_condition
            )
        )
        if reset_channel:
            self._aa = 0.0
            self._bb = 0.0
            self._cc = 0.0
            self._d_state = 0

        self._d_history.append(self._d_state)
        self._prev_bb = self._bb
        self._prev_low = low

        is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else self._was_long
        flat = not is_long

        if long_condition and self._cc != 0.0 and self._d_state == 2 and self._was_long is False:
            self._long_order = self._cc
        elif (
            (short_condition if self.config.trade_in_grey else not long_condition)
            or is_long
            or (
                self._long_order != 0.0
                and high > self._long_order + pips_buy
            )
        ):
            self._long_order = 0.0

        if self._long_order != 0.0:
            self._long_tp = self._pick_long_tp(self._long_order, self._down)
            if is_long:
                self._long_take = self._long_tp if self._long_tp != 0.0 else (
                    self._long_order + self._long_order - self._down
                )
            else:
                if self._long_tp == 0.0:
                    self._long_take = self._long_order + self._long_order - self._down
                else:
                    self._long_take = self._long_tp

        if not trade:
            self._was_long = is_long
            return

        self._execute(high, low, close, is_long=is_long, long_condition=long_condition,
                      pips_sell=pips_sell)
        self._was_long = self.portfolio.is_net_long(self.config.instrument_id)

    def _execute(
        self,
        high: float,
        low: float,
        close: float,
        *,
        is_long: bool,
        long_condition: bool,
        pips_sell: float,
    ) -> None:
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        # Long-only: an unexpected short is closed rather than held.
        exit_hit = is_short
        if is_long:
            stop_long = min(self._down, min(self._recent_lows)) - pips_sell
            take = self._long_take - pips_sell
            exit_hit = (
                low <= stop_long
                or high >= take
                or self._risk_exit_hit(high, low, is_long=True)
            )
        if self._exit_pending or exit_hit:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False

        if (
            self._long_order > 0.0
            and close < self._long_order
            and long_condition
            and not is_long
            and not self._has_pending()
        ):
            self._enter(close)

    def _pick_long_tp(self, long_order: float, down: float) -> float:
        if self._pivot_levels is None or down <= 0.0:
            return 0.0
        r3, r2, r1, pp, s1, s2, s3 = self._pivot_levels
        for level in (s3, s2, s1, pp, r1, r2, r3):
            if level - long_order > long_order - down:
                return level
        return 0.0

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

    def _enter(self, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        return True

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
        for bar_type in (
            self.signal_bar_type,
            self.older_bar_type,
            self.oldest_bar_type,
            self.pivot_bar_type,
        ):
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._sma.reset()
        self._signal_highs.clear()
        self._signal_lows.clear()
        self._older_highs.clear()
        self._older_lows.clear()
        self._oldest_highs.clear()
        self._oldest_lows.clear()
        self._recent_lows.clear()
        self._uw = 0.0
        self._dw = 0.0
        self._ud = 0.0
        self._dd = 0.0
        self._up = 0.0
        self._down = 0.0
        self._weekly_long_priority = False
        self._daily_long_priority = False
        self._aa = 0.0
        self._bb = 0.0
        self._cc = 0.0
        self._d_state = 0
        self._d_history.clear()
        self._prev_bb = 0.0
        self._prev_low = 0.0
        self._long_order = 0.0
        self._long_take = 0.0
        self._long_tp = 0.0
        self._pivot_levels = None
        self._prev_pivot_hlc = None
        self._was_long = False
        self._exit_pending = False
