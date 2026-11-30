from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _DonchianMid:
    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (min(self._lows) + max(self._highs)) / 2.0

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


STRATEGY_SLUG = "ichimoku-tk-cloud-rsi-ma-flip"


class IchimokuTkCloudRsiMaFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    weekly_bar_type: BarType | None = None
    tenkan_period: PositiveInt = 9
    kijun_period: PositiveInt = 26
    senkou_b_period: PositiveInt = 52
    use_ma_filter: bool = True
    ma_fast_period: PositiveInt = 50
    ma_slow_period: PositiveInt = 200
    use_rsi_filter: bool = True
    rsi_period: PositiveInt = 14
    rsi_long_min: PositiveFloat = 70.0
    rsi_short_max: PositiveFloat = 30.0
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 250
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class IchimokuTkCloudRsiMaFlip(Strategy):
    """Ichimoku TK stance with cloud, MA, weekly RSI filters and cloud stop.

    FMZ index 4244 (Multi-Technical-Indicator-Trend-Following-Strategy-with-
    Ichimoku-Cloud-Breakout-and-Stop-Loss-System.md). Long when tenkan>kijun,
    close above cloud, optional MA50>MA200 and weekly RSI>70; short mirrored with
    RSI<30. ``strategy.close`` on close vs kijun or TK cross; cloud-edge stop on
    entry refreshed via ``strategy.exit``. Senkou spans are undelayed like Pine.
    Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``; weekly RSI via ``1-WEEK`` feed.
    Managed ``order_fraction`` replaces Pine default qty.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal (or a signal exit followed by an opposite
    entry signal) closes reduce-only first and defers the new entry until
    ``on_position_closed`` proves the account flat with no pending orders. The cloud-edge
    stop recorded at entry is the loss exit; a stop breach, or an open position without a
    recorded stop (e.g. after a restart), cancels open orders and latches reduce-only
    closes until actually flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    exit latch and missing-stop protection.
    """

    def __init__(self, config: IchimokuTkCloudRsiMaFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        weekly = config.weekly_bar_type
        if weekly is None:
            inst = str(config.instrument_id)
            weekly = BarType.from_str(f"{inst}-1-WEEK-LAST-EXTERNAL")
        self.weekly_bar_type = weekly
        self._tenkan = _DonchianMid(int(config.tenkan_period))
        self._kijun = _DonchianMid(int(config.kijun_period))
        self._senkou_b = _DonchianMid(int(config.senkou_b_period))
        self._tk_sum_hist: deque[float] = deque(maxlen=2)
        self._ma_fast = SimpleMovingAverage(int(config.ma_fast_period))
        self._ma_slow = SimpleMovingAverage(int(config.ma_slow_period))
        self._weekly_rsi = RelativeStrengthIndex(
            int(config.rsi_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._weekly_rsi_value: float | None = None
        self._trailing_stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        if self.config.use_rsi_filter:
            self.request_bars(self.weekly_bar_type, start=start)
            self.subscribe_bars(self.weekly_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)
        elif (
            isinstance(data, Bar)
            and data.bar_type == self.weekly_bar_type
            and self.config.use_rsi_filter
        ):
            self._weekly_rsi.update_raw(data.close.as_double())
            if self._weekly_rsi.initialized:
                self._weekly_rsi_value = float(self._weekly_rsi.value)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.weekly_bar_type and self.config.use_rsi_filter:
            self._weekly_rsi.update_raw(bar.close.as_double())
            if self._weekly_rsi.initialized:
                self._weekly_rsi_value = float(self._weekly_rsi.value)
            return
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None

        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short

        # Risk exit runs on every signal bar, even before the indicators are ready.
        if self._exit_pending or (in_position and self._stop_hit(high, low, is_long=is_long)):
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        closing = False
        if is_long and state["exit_long"]:
            self._close_position()
            is_long = False
            closing = True
        elif is_short and state["exit_short"]:
            self._close_position()
            is_short = False
            closing = True

        entry: tuple[OrderSide, float, float] | None = None
        if state["long_signal"] and self.config.allow_long and not is_long:
            entry = (OrderSide.BUY, close, float(state["cloud_min"]))
        elif state["short_signal"] and self.config.allow_short and not is_short:
            entry = (OrderSide.SELL, close, float(state["cloud_max"]))
        if entry is None:
            return
        if closing:
            # Open the new side only after the close is filled and nothing is pending.
            self._deferred_entry = entry
            return
        if self._has_pending():
            return
        if is_long or is_short:
            self._close_position()
            self._deferred_entry = entry
            return
        self._enter(*entry)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        entry = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(*entry)

    def _close_position(self) -> None:
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._trailing_stop_price = 0.0

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        stop = self._trailing_stop_price
        if stop <= 0.0:
            # Open position without a recorded cloud stop (e.g. restart): exit, never hold unprotected.
            return True
        if is_long:
            return low <= stop
        return high >= stop

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._trailing_stop_price = 0.0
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

    def _advance(self, bar: Bar, *, trade: bool) -> dict[str, float | bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._ma_fast.update_raw(close)
        self._ma_slow.update_raw(close)
        if (
            not self._tenkan.initialized
            or not self._kijun.initialized
            or not self._senkou_b.initialized
            or not self._ma_fast.initialized
            or not self._ma_slow.initialized
        ):
            return None
        if self.config.use_rsi_filter and self._weekly_rsi_value is None:
            return None

        tenkan = float(self._tenkan.value)
        kijun = float(self._kijun.value)
        senkou_b = float(self._senkou_b.value)
        tk_sum = tenkan + kijun
        self._tk_sum_hist.append(tk_sum)
        if len(self._tk_sum_hist) < 2:
            return None
        senkou_a = sum(self._tk_sum_hist) / 2.0 / 2.0
        cloud_max = max(senkou_a, senkou_b)
        cloud_min = min(senkou_a, senkou_b)

        ma_fast = float(self._ma_fast.value)
        ma_slow = float(self._ma_slow.value)
        ma_long = (not self.config.use_ma_filter) or ma_fast > ma_slow
        ma_short = (not self.config.use_ma_filter) or ma_fast < ma_slow

        rsi = self._weekly_rsi_value if self.config.use_rsi_filter else 50.0
        rsi_long = (not self.config.use_rsi_filter) or (
            rsi is not None and rsi > float(self.config.rsi_long_min)
        )
        rsi_short = (not self.config.use_rsi_filter) or (
            rsi is not None and rsi < float(self.config.rsi_short_max)
        )

        long_signal = ma_long and tenkan > kijun and close > cloud_max and rsi_long
        short_signal = ma_short and tenkan < kijun and close < cloud_min and rsi_short
        exit_long = close < kijun or tenkan < kijun
        exit_short = close > kijun or tenkan > kijun

        if not trade:
            return None
        return {
            "long_signal": long_signal,
            "short_signal": short_signal,
            "exit_long": exit_long,
            "exit_short": exit_short,
            "cloud_min": cloud_min,
            "cloud_max": cloud_max,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float, stop: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=qty,
            ),
        )
        self._trailing_stop_price = stop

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
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        if self.config.use_rsi_filter:
            self.unsubscribe_bars(self.weekly_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._tk_sum_hist.clear()
        self._ma_fast.reset()
        self._ma_slow.reset()
        self._weekly_rsi.reset()
        self._weekly_rsi_value = None
        self._trailing_stop_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
