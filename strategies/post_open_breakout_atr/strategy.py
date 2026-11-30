from __future__ import annotations

from collections import deque
from datetime import UTC
from datetime import datetime
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy


class _WilderAverage:
    """Calculate the Wilder moving average used by Pine ATR, RSI, and DMI."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.period:
                self.value = sum(self.seed) / self.period
            return self.value
        self.value = (self.value * (self.period - 1) + value) / self.period
        return self.value

    def reset(self) -> None:
        self.seed = []
        self.value = None


class _Ema:
    """Calculate Pine-style EMA values from consecutive closes."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


class _SourceIndicators:
    """Maintain the completed-bar indicators required by the source strategy."""

    def __init__(self, config: PostOpenBreakoutAtrConfig) -> None:
        self.config = config
        self.closes: deque[float] = deque(maxlen=config.bb_period)
        self.highs: deque[float] = deque(maxlen=config.resistance_lookback + 2)
        self.fast_ema = _Ema(config.ema_period)
        self.long_ema = _Ema(config.ema_long_period)
        self.rsi_gain = _WilderAverage(config.rsi_period)
        self.rsi_loss = _WilderAverage(config.rsi_period)
        self.atr = _WilderAverage(config.atr_period)
        self.dmi_tr = _WilderAverage(config.adx_period)
        self.dmi_plus = _WilderAverage(config.adx_period)
        self.dmi_minus = _WilderAverage(config.adx_period)
        self.adx = _WilderAverage(config.adx_smoothing)
        self.previous_close: float | None = None
        self.previous_high: float | None = None
        self.previous_low: float | None = None
        self.resistance: float | None = None

    def update(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
        timestamp: datetime,
    ) -> tuple[bool, float | None]:
        """Return the source long signal and current ATR after one completed bar."""
        previous_close = self.previous_close
        previous_high = self.previous_high
        previous_low = self.previous_low

        self.closes.append(close)
        self.highs.append(high)
        fast_ema = self.fast_ema.update(close)
        long_ema = self.long_ema.update(close)

        if previous_close is not None:
            change = close - previous_close
            average_gain = self.rsi_gain.update(max(change, 0.0))
            average_loss = self.rsi_loss.update(max(-change, 0.0))
        else:
            average_gain = None
            average_loss = None

        true_range = high - low
        if previous_close is not None:
            true_range = max(true_range, abs(high - previous_close), abs(low - previous_close))
        atr = self.atr.update(true_range)

        plus_dm = 0.0
        minus_dm = 0.0
        if previous_high is not None and previous_low is not None:
            up_move = high - previous_high
            down_move = previous_low - low
            plus_dm = up_move if up_move > down_move and up_move > 0.0 else 0.0
            minus_dm = down_move if down_move > up_move and down_move > 0.0 else 0.0
        smoothed_tr = self.dmi_tr.update(true_range)
        smoothed_plus = self.dmi_plus.update(plus_dm)
        smoothed_minus = self.dmi_minus.update(minus_dm)
        adx_value: float | None = None
        if smoothed_tr is not None and smoothed_plus is not None and smoothed_minus is not None:
            plus_di = 100.0 * smoothed_plus / smoothed_tr if smoothed_tr > 0.0 else 0.0
            minus_di = 100.0 * smoothed_minus / smoothed_tr if smoothed_tr > 0.0 else 0.0
            di_sum = plus_di + minus_di
            dx = 100.0 * abs(plus_di - minus_di) / di_sum if di_sum > 0.0 else 0.0
            adx_value = self.adx.update(dx)

        self.previous_close = close
        self.previous_high = high
        self.previous_low = low

        # Pine calculates both bands, but the entry condition uses only their SMA basis.
        sma = sum(self.closes) / self.config.bb_period if len(self.closes) == self.config.bb_period else None
        rsi: float | None = None
        if average_gain is not None and average_loss is not None:
            if average_loss == 0.0:
                rsi = 100.0 if average_gain > 0.0 else 50.0
            else:
                rsi = 100.0 - 100.0 / (1.0 + average_gain / average_loss)

        touches = self._update_resistance()
        in_open_window = source_open_window(timestamp)
        lateral = (
            sma is not None
            and abs(close - sma) < self.config.consolidation_tolerance * close
            and in_open_window
        )
        breakout = self.resistance is not None and close > self.resistance and touches >= 2
        avoids_pullback = self._avoids_two_red_bars(open_price, close)
        ready = rsi is not None and adx_value is not None and atr is not None
        long_signal = bool(
            ready
            and breakout
            and lateral
            and close > fast_ema
            and rsi > self.config.rsi_threshold
            and adx_value > self.config.adx_threshold
            and avoids_pullback
            and close > long_ema
            and close < open_price
            and in_open_window
        )
        return long_signal, atr

    def _update_resistance(self) -> int:
        if len(self.highs) < self.config.resistance_lookback + 2:
            return 0
        values = list(self.highs)
        current_index = len(values) - 1
        touches = 0
        for offset in range(1, self.config.resistance_lookback + 1):
            index = current_index - offset
            if values[index] > values[index - 1] and values[index] > values[index + 1]:
                self.resistance = values[index]
                touches += 1
        return touches

    def _avoids_two_red_bars(self, open_price: float, close: float) -> bool:
        bars = getattr(self, "_recent_red", deque(maxlen=2))
        avoids_pullback = len(bars) < 2 or not all(bars)
        bars.append(close < open_price)
        self._recent_red = bars
        return avoids_pullback

    def reset(self) -> None:
        self.__init__(self.config)


def source_open_window(timestamp: datetime) -> bool:
    """Return whether a UTC candle opening time is inside either source session."""
    timestamp = timestamp.astimezone(UTC)
    dax_open = 8 <= timestamp.hour < 12
    us_open = (timestamp.hour == 15 and timestamp.minute >= 30) or 16 <= timestamp.hour < 19
    return dax_open or us_open


def dynamic_exit_prices(
    close: float,
    atr: float,
    stop_loss_multiplier: float,
    take_profit_multiplier: float,
) -> tuple[float, float]:
    """Return stop-loss and take-profit prices refreshed by Pine on each bar."""
    return (
        close - atr * stop_loss_multiplier,
        close + atr * take_profit_multiplier,
    )


STRATEGY_SLUG = "post-open-breakout-atr"


def _validate_managed(config) -> None:
    if config.leverage < 1.0:
        raise ValueError("leverage must be >= 1")
    if config.max_total_exposure_fraction > 1.0:
        raise ValueError("max_total_exposure_fraction must be <= 1")
    if config.order_fraction > config.max_total_exposure_fraction:
        raise ValueError("order_fraction exceeds exposure envelope")
    if not 0.1 <= config.stop_loss_pct < 100.0:
        raise ValueError("stop_loss_pct must be at least 0.1 and below 100")


class PostOpenBreakoutAtrConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the post-open breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_period: PositiveInt = 14
    bb_std_multiplier: PositiveFloat = 1.5
    ema_period: PositiveInt = 10
    ema_long_period: PositiveInt = 200
    rsi_period: PositiveInt = 7
    rsi_threshold: PositiveFloat = 30.0
    adx_period: PositiveInt = 7
    adx_smoothing: PositiveInt = 7
    adx_threshold: PositiveFloat = 10.0
    atr_period: PositiveInt = 14
    stop_loss_multiplier: PositiveFloat = 2.0
    take_profit_multiplier: PositiveFloat = 4.0
    resistance_lookback: PositiveInt = 20
    consolidation_tolerance: PositiveFloat = 0.01
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 14
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.001861
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00223


class PostOpenBreakoutAtr(Strategy):
    """Migrate the completed-bar long behavior of FMZ strategy 471686.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. The legacy fixed 1 ETH order maps to ``order_fraction``
    0.001861 at venue leverage 10 (1 x median daily ETHUSDT close 1,860.57 over the
    benchmark window / (100,000 x 10)). The source ATR stop/target pair is re-anchored to
    each completed close, so it is kept as reduce-only venue orders sized from the
    actual position but is not treated as the loss exit. The added ``stop_loss_pct`` loss
    exit (not in the source) closes reduce-only when a completed bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, position-sized protective
    orders, stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: PostOpenBreakoutAtrConfig) -> None:
        super().__init__(config)
        if config.stop_loss_multiplier < 0.1:
            raise ValueError("stop_loss_multiplier must be at least 0.1")
        _validate_managed(config)
        self.instrument: Instrument | None = None
        self.indicators = _SourceIndicators(config)
        self.protective_orders: list[Order] = []
        self.current_atr: float | None = None
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Unable to resolve instrument: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        long_signal = self._update_indicators(bar)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = False
        if self.current_atr is None:
            return

        if is_long:
            self._replace_protective_orders(bar.close.as_double(), self.current_atr)
            return
        if self._has_pending() or not long_signal:
            return
        self._submit_entry(bar.close.as_double())

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.protective_orders = []
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _update_indicators(self, bar: Bar) -> bool:
        # Nautilus timestamps completed external bars at the close; Pine hour uses the open.
        timestamp = datetime.fromtimestamp(bar.ts_event / 1_000_000_000, tz=UTC) - timedelta(hours=1)
        long_signal, self.current_atr = self.indicators.update(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
            timestamp,
        )
        return long_signal

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _submit_entry(self, price: float) -> None:
        """Submit only the entry; Pine first creates exits on the next completed bar."""
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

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

    def _replace_protective_orders(self, close: float, atr: float) -> None:
        assert self.instrument is not None
        stop_loss, take_profit = dynamic_exit_prices(
            close,
            atr,
            self.config.stop_loss_multiplier,
            self.config.take_profit_multiplier,
        )
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return
        quantity = positions[0].quantity
        try:
            stop_price = self.instrument.make_price(stop_loss)
            target_price = self.instrument.make_price(take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to replace protective orders: {exc}")
            return
        self.cancel_all_orders(self.config.instrument_id)
        stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            trigger_price=stop_price,
            reduce_only=True,
        )
        target_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=quantity,
            price=target_price,
            reduce_only=True,
        )
        self.protective_orders = [stop_order, target_order]
        self.submit_order_list(self.order_factory.create_list(self.protective_orders))

    def on_order_filled(self, event) -> None:
        """Cancel the sibling exit after one replacement order fills."""
        if not any(order.client_order_id == event.client_order_id for order in self.protective_orders):
            return
        for order in self.protective_orders:
            if order.client_order_id != event.client_order_id and order.is_open:
                self.cancel_order(order)
        self.protective_orders = []

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self.indicators.reset()
        self.protective_orders = []
        self.current_atr = None
