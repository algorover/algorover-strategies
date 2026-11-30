from __future__ import annotations

from collections import deque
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
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "equilibrium-baseline-atr-pullback-flip"


def percentile_nearest_rank(values: list[float], percentage: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = int((percentage / 100.0) * len(ordered) + 0.999999)
    rank = max(1, min(rank, len(ordered)))
    return ordered[rank - 1]


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class EquilibriumBaselineAtrPullbackFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    equilibrium_length: PositiveInt = 9
    candles_for_trend: PositiveInt = 7
    max_pullback_candles: PositiveInt = 2
    atr_length: PositiveInt = 14
    atr_average_length: PositiveInt = 200
    atr_percentile: PositiveInt = 60
    use_reverse: bool = True
    stop_multiplier: PositiveFloat = 2.0
    use_tp_sl: bool = True
    use_big_candle_exit: bool = True
    big_candle_multiplier: PositiveFloat = 1.0
    warmup_days: PositiveInt = 220
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EquilibriumBaselineAtrPullbackFlip(Strategy):
    """Equilibrium baseline pullback with ATR brackets and big-candle exit.

    FMZ index 4225 (Multi-Equilibrium-Price-Trend-Following-and-Reversal-Trading-Strategy.md).
    Ichimoku-style baseline equilibrium; trend after N closes on one side; first pullback
    arms buy-stop/limit per ``use_reverse`` (default reversal); ATR percentile brackets;
    big-candle exit beyond equilibrium ± ATR band. Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``. Pending stop/limit approximated via trigger-high/low fills.
    ``order_fraction`` replaces Pine account-risk sizing.

    Managed runtime contract: one netting position sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. A reversal closes reduce-only first
    and opens the new side, arming its ATR bracket, only once flat with no working orders
    (dropped at the next bar). The ATR bracket fixed at entry is the loss exit
    (``use_tp_sl`` must stay enabled); a bracket hit or big-candle exit cancels orders
    and latches reduce-only closes until actually flat. A position found without
    recorded brackets (e.g. after a restart) has them rebuilt from its average fill and
    the current percentile ATR, or is closed when that ATR is not ready.
    """

    def __init__(self, config: EquilibriumBaselineAtrPullbackFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not config.use_tp_sl:
            raise ValueError("use_tp_sl must be enabled: the ATR bracket is the loss exit")
        if config.stop_multiplier < 0.1:
            raise ValueError("stop_multiplier must be at least 0.1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        eq_len = int(config.equilibrium_length)
        self._highs: deque[float] = deque(maxlen=eq_len)
        self._lows: deque[float] = deque(maxlen=eq_len)
        self._atr = _WilderAtr(int(config.atr_length))
        self._atr_history: deque[float] = deque(maxlen=int(config.atr_average_length))
        self._bull_count = 0
        self._bear_count = 0
        self._is_bull_trend = False
        self._is_bear_trend = False
        self._long_condition = False
        self._short_condition = False
        self._long_line = 0.0
        self._short_line = 0.0
        self._prev_bull_trend = False
        self._prev_bear_trend = False
        self._prev_bear_count = 0
        self._prev_bull_count = 0
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_ref = 0.0
        self._exit_pending = False
        self._pending_reversal: tuple[OrderSide, float, float, float, float] | None = None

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
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        state = self._advance(bar, trade=True)
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        if not self._exit_pending and in_position and self._stop_price <= 0.0:
            atr_avg = float(state["atr_averaged"]) if state is not None else 0.0
            self._rebuild_brackets(long=is_long, atr_avg=atr_avg)
        if not self._exit_pending and in_position:
            if is_long and (low <= self._stop_price or high >= self._take_profit_price):
                self._exit_pending = True
            elif is_short and (high >= self._stop_price or low <= self._take_profit_price):
                self._exit_pending = True
            elif state is not None and state["big_candle_exit"]:
                self._exit_pending = True
            if self._exit_pending:
                self._clear_brackets()
        if self._exit_pending:
            # No entry on the exit path, even once the latch releases.
            self._run_exit_latch(in_position)
            return
        if state is None or self._has_pending():
            return

        atr_avg = float(state["atr_averaged"])
        ref = float(state["entry_ref"])
        distance = float(self.config.stop_multiplier) * atr_avg
        if state["fill_long"] and not is_long:
            side, stop, target = OrderSide.BUY, ref - distance, ref + distance
        elif state["fill_short"] and not is_short:
            side, stop, target = OrderSide.SELL, ref + distance, ref - distance
        else:
            return
        if atr_avg <= 0.0:
            stop = target = 0.0
        if in_position:
            # Close the opposite side first; open only once actually flat.
            self._clear_brackets()
            self._pending_reversal = (side, close, stop, target, ref)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close, stop, target, ref)

    def _rebuild_brackets(self, *, long: bool, atr_avg: float) -> None:
        """Restart without recorded brackets: rebuild from the average fill and ATR."""
        average = self._average_fill()
        if average is None or atr_avg <= 0.0:
            self._exit_pending = True
            return
        distance = float(self.config.stop_multiplier) * atr_avg
        if long:
            self._stop_price, self._take_profit_price = average - distance, average + distance
        else:
            self._stop_price, self._take_profit_price = average + distance, average - distance
        self._entry_ref = average

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._highs.append(high)
        self._lows.append(low)
        atr_val = self._atr.update(high, low, close)
        if atr_val is not None:
            self._atr_history.append(atr_val)
        if len(self._highs) < int(self.config.equilibrium_length):
            return None

        equilibrium = (min(self._lows) + max(self._highs)) / 2.0
        atr_averaged = (
            percentile_nearest_rank(list(self._atr_history), float(self.config.atr_percentile))
            if len(self._atr_history) >= int(self.config.atr_average_length)
            else 0.0
        )
        eq_top = equilibrium + atr_averaged * float(self.config.big_candle_multiplier)
        eq_bottom = equilibrium - atr_averaged * float(self.config.big_candle_multiplier)

        self._prev_bull_trend = self._is_bull_trend
        self._prev_bear_trend = self._is_bear_trend
        self._prev_bear_count = self._bear_count
        self._prev_bull_count = self._bull_count

        if not self._is_bull_trend and close > equilibrium:
            self._bull_count += 1
            self._bear_count = 0
            self._is_bear_trend = False
        if not self._is_bear_trend and close < equilibrium:
            self._bear_count += 1
            self._bull_count = 0
            self._is_bull_trend = False

        trend_n = int(self.config.candles_for_trend)
        if self._bull_count >= trend_n:
            self._is_bull_trend = True
            self._is_bear_trend = False
            self._bull_count = 0
            self._bear_count = 0
        if self._bear_count >= trend_n:
            self._is_bear_trend = True
            self._is_bull_trend = False
            self._bull_count = 0
            self._bear_count = 0

        fill_long = fill_short = False
        entry_ref = 0.0

        if self._prev_bull_trend and close < equilibrium and atr_averaged > 0.0:
            if self.config.use_reverse:
                self._long_condition = True
                self._long_line = high
                self._is_bull_trend = False
            else:
                self._long_condition = True
                self._long_line = high
                self._is_bull_trend = False

        if self._prev_bear_trend and close > equilibrium and atr_averaged > 0.0:
            if self.config.use_reverse:
                self._short_condition = True
                self._short_line = low
                self._is_bear_trend = False
            else:
                self._short_condition = True
                self._short_line = low
                self._is_bear_trend = False

        if self._long_condition and self._prev_bear_count >= int(self.config.max_pullback_candles):
            self._long_condition = False
            self._bull_count = 0
            self._long_line = 0.0

        if self._short_condition and self._prev_bull_count >= int(self.config.max_pullback_candles):
            self._short_condition = False
            self._bear_count = 0
            self._short_line = 0.0

        if self._long_condition and self._long_line > 0.0 and high >= self._long_line:
            if self.config.use_reverse:
                fill_short = trade
            else:
                fill_long = trade
            entry_ref = self._long_line
            self._long_line = 0.0
            self._long_condition = False

        if self._short_condition and self._short_line > 0.0 and low <= self._short_line:
            if self.config.use_reverse:
                fill_long = trade
            else:
                fill_short = trade
            entry_ref = self._short_line
            self._short_line = 0.0
            self._short_condition = False

        big_candle_exit = False
        if trade and self.config.use_big_candle_exit:
            big_candle_exit = close > eq_top or close < eq_bottom

        if not trade:
            return None
        return {
            "fill_long": fill_long,
            "fill_short": fill_short,
            "entry_ref": entry_ref,
            "atr_averaged": atr_averaged,
            "big_candle_exit": big_candle_exit,
        }

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._entry_ref = 0.0

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _run_exit_latch(self, in_position: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float, stop: float, target: float, ref: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        self._stop_price = stop
        self._take_profit_price = target
        self._entry_ref = ref

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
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
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
                ),
            )
        except OrderSizingError as error:
            emit_order_sizing_rejection(
                strategy_slug=STRATEGY_SLUG,
                instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug=STRATEGY_SLUG,
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "current_equity": snapshot.current_equity,
                "current_gross_exposure": snapshot.current_gross_exposure,
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._atr_history.clear()
        self._bull_count = 0
        self._bear_count = 0
        self._is_bull_trend = False
        self._is_bear_trend = False
        self._long_condition = False
        self._short_condition = False
        self._long_line = 0.0
        self._short_line = 0.0
        self._prev_bull_trend = False
        self._prev_bear_trend = False
        self._prev_bear_count = 0
        self._prev_bull_count = 0
        self._clear_brackets()
        self._exit_pending = False
        self._pending_reversal = None
