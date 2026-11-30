from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "qullamaggie-swing-ma-breakout-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class QullamaggieSwingMaBreakoutLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    pivot_left: PositiveInt = 3
    pivot_right: PositiveInt = 3
    stop_lookback: PositiveInt = 3
    ma1_length: PositiveInt = 10
    ma2_length: PositiveInt = 20
    ma3_length: PositiveInt = 50
    use_ma_filter: bool = True
    use_second_ma_trail: bool = True
    use_atr_filter: bool = False
    atr_length: PositiveInt = 14
    atr_percent: PositiveFloat = 100.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QullamaggieSwingMaBreakoutLong(Strategy):
    """Qullamaggie swing-high breakout long with MA trail exit.

    FMZ index 5125 (突破追踪策略Qullamaggie-Breakout-Tracking-Strategy.md). Long-only
    pivot-high stop entry above slow MA filter; initial stop at ``lowest(low, stop_lookback)``
    and MA trail exit when prior low is above the trail MA. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Optional daily ATR width filter defaults off like Pine.

    Changelog 2026-08-20: initial port.
    Changelog 2026-08-20: snapshot prev OHLC before _advance for crossover entry and MA trail exit.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction``). The source swing-low stop is the loss exit. A
    swing level cannot be rebuilt from a preset distance, so a long position without
    recorded entry/stop state (e.g. after a restart) or without a strategy position record
    is closed. Stop exits latch until flat with nothing pending.
    """

    def __init__(self, config: QullamaggieSwingMaBreakoutLongConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        pl = int(config.pivot_left)
        pr = int(config.pivot_right)
        self._highs: deque[float] = deque(maxlen=pl + pr + 4)
        self._lows: deque[float] = deque(maxlen=int(config.stop_lookback))
        self._ma1 = SimpleMovingAverage(int(config.ma1_length))
        self._ma2 = SimpleMovingAverage(int(config.ma2_length))
        self._ma3 = SimpleMovingAverage(int(config.ma3_length))
        self._atr = AverageTrueRange(int(config.atr_length), ma_type=MovingAverageType.WILDER)
        self._buy_level: float | None = None
        self._stop_level: float | None = None
        self._prev_close: float | None = None
        self._prev_low: float | None = None
        self._prev_stop_level: float | None = None
        self._prev_high: float | None = None
        self._in_position = False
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
        prev_high = self._prev_high
        prev_low = self._prev_low
        prev_close = self._prev_close

        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop = self._stop_level
        if (
            self._exit_pending
            or (is_long and self._missing_stop_state())
            or (is_long and stop is not None and low <= stop)
        ):
            self._latch_exit(is_long)
            return
        if state is None or self._has_pending():
            return

        if is_long or self._in_position:
            trail_ma = state["trail_ma"]
            if (
                prev_low is not None
                and prev_close is not None
                and trail_ma is not None
                and prev_low > trail_ma
                and _crossed_under(prev_close, trail_ma, close, trail_ma)
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._in_position = False
                self._stop_level = None
                return

        if is_long or self._in_position or self._has_pending():
            return

        buy_level = state["buy_level"]
        if buy_level is None:
            return
        if not state["buy_conditions"]:
            return
        if (
            prev_high is not None
            and prev_high <= buy_level
            and high > buy_level
            and self._enter(OrderSide.BUY, close)
        ):
            self._in_position = True
            self._stop_level = state["stop_level"]

    def _missing_stop_state(self) -> bool:
        """A long without a strategy record or recorded stop cannot rebuild its swing stop."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        return not positions or not self._in_position or self._stop_level is None

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._in_position = False
        self._stop_level = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool | None] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        prev_close = self._prev_close if self._prev_close is not None else close

        self._ma1.update_raw(close)
        self._ma2.update_raw(close)
        self._ma3.update_raw(close)
        self._atr.update_raw(high, low, close)

        pivot_high = self._detect_pivot_high()
        if pivot_high is not None:
            self._buy_level = pivot_high

        stop_level = self._stop_level
        if not self._in_position and len(self._lows) >= int(self.config.stop_lookback):
            stop_level = min(self._lows)
        elif self._in_position:
            stop_level = self._stop_level

        ma3 = float(self._ma3.value) if self._ma3.initialized else None
        trail_ma = (
            float(self._ma2.value)
            if self.config.use_second_ma_trail and self._ma2.initialized
            else float(self._ma1.value)
            if self._ma1.initialized
            else None
        )
        buy_level = self._buy_level
        buy_conditions = buy_level is not None
        if buy_conditions and self.config.use_ma_filter and ma3 is not None:
            buy_conditions = buy_level > ma3
        if (
            buy_conditions
            and self.config.use_atr_filter
            and self._atr.initialized
            and buy_level is not None
            and self._prev_stop_level is not None
        ):
            atr_value = float(self._atr.value) * float(self.config.atr_percent) * 0.01
            buy_conditions = (buy_level - self._prev_stop_level) < atr_value

        self._prev_stop_level = stop_level
        self._prev_high = high
        self._prev_low = low
        self._prev_close = close
        self._highs.append(high)
        self._lows.append(low)

        if not trade or not self._ma1.initialized:
            return None
        return {
            "buy_level": buy_level,
            "buy_conditions": buy_conditions,
            "stop_level": stop_level,
            "trail_ma": trail_ma,
            "prev_close": prev_close,
        }

    def _detect_pivot_high(self) -> float | None:
        pl = int(self.config.pivot_left)
        pr = int(self.config.pivot_right)
        if len(self._highs) < pl + pr + 1:
            return None
        values = list(self._highs)
        center = len(values) - pr - 1
        if center < pl:
            return None
        segment = values[center - pl : center + pr + 1]
        candidate = values[center]
        if candidate == max(segment) and segment.count(candidate) == 1:
            return candidate
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._ma1.reset()
        self._ma2.reset()
        self._ma3.reset()
        self._atr.reset()
        self._buy_level = None
        self._stop_level = None
        self._prev_close = None
        self._prev_low = None
        self._prev_stop_level = None
        self._prev_high = None
        self._in_position = False
        self._exit_pending = False
