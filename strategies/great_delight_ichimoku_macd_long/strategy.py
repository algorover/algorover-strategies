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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "great-delight-ichimoku-macd-long"


def _donchian_mid(highs: deque[float], lows: deque[float]) -> float:
    return (min(lows) + max(highs)) / 2.0


class GreatDelightIchimokuMacdLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    conversion_periods: PositiveInt = 9
    base_periods: PositiveInt = 26
    lagging_span_periods: PositiveInt = 52
    displacement: PositiveInt = 26
    sma_period: PositiveInt = 200
    ema_period: PositiveInt = 20
    macd_fast: PositiveInt = 12
    macd_slow: PositiveInt = 26
    macd_signal: PositiveInt = 9
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.38


class GreatDelightIchimokuMacdLong(Strategy):
    """Ichimoku cloud + MACD + SMA200 sticky long-only stance.

    FMZ index 4346 (The-Great-Delight-Multifactor-Quantitative-Strategy.md). Pine
    ``strategy.entry(\"Buy\")`` when sticky ``buy_entry``; ``strategy.close`` on
    ``sell_entry``. Ichimoku uses Donchian mids; cloud from displaced span A/B.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Changelog 2026-08-19: cloud edges use ``leadLine[displacement-1]`` via ``[-displacement]``
    history indexing; ``buy_entry`` recomputed each bar (not sticky) per Pine ``if`` assignment.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The added ``stop_loss_pct`` loss exit (not in the source)
    closes reduce-only when a completed bar breaches the percentage below the actual
    average entry price, then latches (cancel open orders, keep closing) until flat with
    nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, stop_loss_pct loss exit
    and exit latch.
    """

    def __init__(self, config: GreatDelightIchimokuMacdLongConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        conv = int(config.conversion_periods)
        base = int(config.base_periods)
        lag = int(config.lagging_span_periods)
        disp = int(config.displacement)
        self._conv_highs: deque[float] = deque(maxlen=conv)
        self._conv_lows: deque[float] = deque(maxlen=conv)
        self._base_highs: deque[float] = deque(maxlen=base)
        self._base_lows: deque[float] = deque(maxlen=base)
        self._lag_highs: deque[float] = deque(maxlen=lag)
        self._lag_lows: deque[float] = deque(maxlen=lag)
        self._span_a_history: deque[float] = deque(maxlen=disp + 1)
        self._span_b_history: deque[float] = deque(maxlen=disp + 1)
        self._ema = ExponentialMovingAverage(int(config.ema_period))
        self._sma = SimpleMovingAverage(int(config.sma_period))
        self._ema_fast = ExponentialMovingAverage(int(config.macd_fast))
        self._ema_slow = ExponentialMovingAverage(int(config.macd_slow))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal))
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
        signals = self._advance(bar, trade=True)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        stop_hit = is_long and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=True,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(is_long):
                return
            is_long = False
        if signals is None or self._has_pending():
            return

        buy_entry, sell_entry = signals
        close = bar.close.as_double()

        if sell_entry and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if buy_entry and not is_long:
            self._enter(OrderSide.BUY, close)

    def _cloud_levels(self) -> tuple[float, float] | None:
        disp = int(self.config.displacement)
        if len(self._span_a_history) < disp + 1 or len(self._span_b_history) < disp + 1:
            return None
        upper = self._span_a_history[-disp]
        bottom = self._span_b_history[-disp]
        return upper, bottom

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()

        self._conv_highs.append(high)
        self._conv_lows.append(low)
        self._base_highs.append(high)
        self._base_lows.append(low)
        self._lag_highs.append(high)
        self._lag_lows.append(low)

        conv_len = int(self.config.conversion_periods)
        base_len = int(self.config.base_periods)
        lag_len = int(self.config.lagging_span_periods)

        if (
            len(self._conv_highs) < conv_len
            or len(self._base_highs) < base_len
            or len(self._lag_highs) < lag_len
        ):
            return None

        conversion = _donchian_mid(self._conv_highs, self._conv_lows)
        base = _donchian_mid(self._base_highs, self._base_lows)
        span_a = (conversion + base) / 2.0
        span_b = _donchian_mid(self._lag_highs, self._lag_lows)
        self._span_a_history.append(span_a)
        self._span_b_history.append(span_b)

        self._ema.update_raw(close)
        self._sma.update_raw(close)
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)

        if not (
            self._ema.initialized
            and self._sma.initialized
            and self._ema_fast.initialized
            and self._ema_slow.initialized
        ):
            if self._ema_fast.initialized and self._ema_slow.initialized:
                macd_line = float(self._ema_fast.value) - float(self._ema_slow.value)
                self._macd_signal.update_raw(macd_line)
            return None

        macd_line = float(self._ema_fast.value) - float(self._ema_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            return None

        cloud = self._cloud_levels()
        if cloud is None:
            return None

        uppercloud, bottomcloud = cloud
        ema = float(self._ema.value)
        sma200 = float(self._sma.value)
        delta = macd_line - float(self._macd_signal.value)
        cloud_min = min(uppercloud, bottomcloud)
        cloud_max = max(uppercloud, bottomcloud)

        buy_entry = False
        if (
            (uppercloud > bottomcloud or close > cloud_max)
            and close > ema
            and (delta > 0 and close > cloud_min)
        ) or (
            close < sma200
            and delta > 0
            and close > ema
            and (uppercloud > bottomcloud or close > cloud_max)
        ):
            buy_entry = True
        if close < ema and (
            (delta < 0 and close < cloud_min)
            or (uppercloud < bottomcloud and close > cloud_max)
        ):
            buy_entry = False

        sell_entry = False
        if (
            (uppercloud < bottomcloud or close < cloud_min)
            and close < ema
            and (delta < 0 and close < cloud_max)
        ) or (
            close > sma200
            and delta < 0
            and close < ema
            and (uppercloud < bottomcloud or close < cloud_min)
        ):
            sell_entry = True
        if close > ema and (
            (delta > 0 and close > cloud_max)
            or (uppercloud > bottomcloud and close < cloud_min)
        ):
            sell_entry = False

        if not trade:
            return None
        return buy_entry, sell_entry

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Check the loss exit from the actual average entry price (restart safe)."""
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
        self._conv_highs.clear()
        self._conv_lows.clear()
        self._base_highs.clear()
        self._base_lows.clear()
        self._lag_highs.clear()
        self._lag_lows.clear()
        self._span_a_history.clear()
        self._span_b_history.clear()
        self._exit_pending = False
