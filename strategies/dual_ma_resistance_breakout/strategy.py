from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def simple_moving_average(values: list[float], period: int) -> float | None:
    """Return the trailing simple moving average when enough values exist."""
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def pine_rsi(closes: list[float], period: int) -> float | None:
    """Return Wilder's RSI with initialization equivalent to Pine ta.rsi."""
    if len(closes) <= period:
        return None
    changes = [closes[index] - closes[index - 1] for index in range(1, len(closes))]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = sum(gains[:period]) / period
    average_loss = sum(losses[:period]) / period
    for index in range(period, len(changes)):
        average_gain = (average_gain * (period - 1) + gains[index]) / period
        average_loss = (average_loss * (period - 1) + losses[index]) / period
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 50.0
    return 100.0 - 100.0 / (1.0 + average_gain / average_loss)


def crossed(previous_fast: float, previous_slow: float, fast: float, slow: float) -> bool:
    """Return whether either moving average crossed the other on this bar."""
    crossed_over = fast > slow and previous_fast <= previous_slow
    crossed_under = fast < slow and previous_fast >= previous_slow
    return crossed_over or crossed_under


def take_profit_price(entry_price: float, multiplier: float) -> float:
    """Return the source limit price relative to the filled entry price."""
    return entry_price * multiplier


def stop_loss_triggered(low: float, entry_price: float, multiplier: float) -> bool:
    """Preserve the source's strict intrabar-low stop comparison."""
    return low < entry_price * multiplier


def should_enter_long(
    *,
    close: float,
    high: float,
    previous_high: float,
    volume: float,
    volume_average: float,
    fast_sma: float,
    medium_sma: float,
    slow_sma: float,
    rsi: float,
    ma_cross: bool,
    bars_since_sell: int,
    wait_bars: int,
    ma_distance_multiplier: float,
    near_high_multiplier: float,
    rsi_threshold: float,
) -> bool:
    """Evaluate the source entry expression without changing its direction."""
    can_buy_after_cross = ma_cross and close > previous_high
    can_buy_after_wait = bars_since_sell > wait_bars
    close_near_high = close >= high * near_high_multiplier and close <= high
    return (
        (can_buy_after_cross or can_buy_after_wait)
        and close > fast_sma
        and close > fast_sma * ma_distance_multiplier
        and close > medium_sma
        and close > slow_sma
        and close > previous_high
        and rsi > rsi_threshold
        and volume > volume_average
        and not close_near_high
    )


STRATEGY_SLUG = "dual-ma-resistance-breakout"


class DualMaResistanceBreakoutConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only moving-average breakout strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    fast_period: PositiveInt = 20
    medium_period: PositiveInt = 44
    slow_period: PositiveInt = 100
    rsi_period: PositiveInt = 14
    volume_period: PositiveInt = 10
    profit_target_multiplier: PositiveFloat = 1.15
    stop_loss_multiplier: PositiveFloat = 0.97
    wait_bars: PositiveInt = 10
    ma_distance_multiplier: PositiveFloat = 1.01
    near_high_multiplier: PositiveFloat = 0.993
    rsi_threshold: PositiveFloat = 50.0
    warmup_days: PositiveInt = 5
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DualMaResistanceBreakout(Strategy):
    """Migrate the completed one-hour bar behavior of FMZ strategy 440535.

    Managed runtime (V3): one long position sized by capital_fraction_decision
    against the Runtime exposure snapshot (replaces the fixed 1.0 BTC quantity).
    The source stop from the actual average fill latches a reduce-only exit
    (cancel orders, keep closing) until flat with no pending orders.
    """

    def __init__(self, config: DualMaResistanceBreakoutConfig) -> None:
        if not config.fast_period < config.medium_period < config.slow_period:
            raise ValueError("SMA periods must satisfy fast_period < medium_period < slow_period")
        if config.profit_target_multiplier <= 1.0:
            raise ValueError("Profit target multiplier must be greater than one")
        if not 0.01 <= config.stop_loss_multiplier < 1.0:
            raise ValueError("Stop loss multiplier must be in [0.01, 1)")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.near_high_multiplier > 1.0:
            raise ValueError("Near-high multiplier must not exceed one")
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.closes: list[float] = []
        self.highs: deque[float] = deque(maxlen=2)
        self.volumes: deque[float] = deque(maxlen=config.volume_period)
        self.previous_fast_sma: float | None = None
        self.previous_medium_sma: float | None = None
        self.bar_index = -1
        self.last_sell_bar = 0
        self.entry_order_id = None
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
            self._process_bar(data, allow_entry=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.config.bar_type and self.instrument is not None:
            self._process_bar(bar, allow_entry=True)

    def _process_bar(self, bar: Bar, *, allow_entry: bool) -> None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        previous_high = self.highs[-1] if self.highs else None
        self.closes.append(close)
        self.highs.append(high)
        self.volumes.append(volume)
        self.bar_index += 1

        closes = list(self.closes)
        volumes = list(self.volumes)
        fast_sma = simple_moving_average(closes, self.config.fast_period)
        medium_sma = simple_moving_average(closes, self.config.medium_period)
        slow_sma = simple_moving_average(closes, self.config.slow_period)
        rsi = pine_rsi(closes, self.config.rsi_period)
        volume_average = simple_moving_average(volumes, self.config.volume_period)
        ready = None not in (fast_sma, medium_sma, slow_sma, rsi, volume_average, previous_high)

        if allow_entry and self._exit_pending:
            self._latch_exit()
            if self._exit_pending:
                self.previous_fast_sma = fast_sma
                self.previous_medium_sma = medium_sma
                return

        if allow_entry and self.portfolio.is_net_long(self.config.instrument_id):
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
            if positions and stop_loss_triggered(
                low,
                positions[0].avg_px_open,
                self.config.stop_loss_multiplier,
            ):
                self._latch_exit()

        if allow_entry and ready and not self.portfolio.is_net_long(self.config.instrument_id):
            assert fast_sma is not None
            assert medium_sma is not None
            assert slow_sma is not None
            assert rsi is not None
            assert volume_average is not None
            assert previous_high is not None
            ma_cross = (
                self.previous_fast_sma is not None
                and self.previous_medium_sma is not None
                and crossed(self.previous_fast_sma, self.previous_medium_sma, fast_sma, medium_sma)
            )
            if not self._has_pending_orders() and should_enter_long(
                close=close,
                high=high,
                previous_high=previous_high,
                volume=volume,
                volume_average=volume_average,
                fast_sma=fast_sma,
                medium_sma=medium_sma,
                slow_sma=slow_sma,
                rsi=rsi,
                ma_cross=ma_cross,
                bars_since_sell=self.bar_index - self.last_sell_bar,
                wait_bars=self.config.wait_bars,
                ma_distance_multiplier=self.config.ma_distance_multiplier,
                near_high_multiplier=self.config.near_high_multiplier,
                rsi_threshold=self.config.rsi_threshold,
            ):
                self._submit_entry(close)

        self.previous_fast_sma = fast_sma
        self.previous_medium_sma = medium_sma

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _latch_exit(self) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if not self.portfolio.is_flat(self.config.instrument_id):
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _submit_entry(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.entry_order_id = order.client_order_id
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

    def on_order_filled(self, event) -> None:
        if event.client_order_id != self.entry_order_id or self.instrument is None:
            return
        if self._exit_pending:
            return
        price = self.instrument.make_price(
            take_profit_price(event.last_px.as_double(), self.config.profit_target_multiplier),
        )
        order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.SELL,
            quantity=event.last_qty,
            price=price,
            reduce_only=True,
        )
        self.submit_order(order)

    def on_position_closed(self, event) -> None:
        self.last_sell_bar = self.bar_index + 1
        self.entry_order_id = None

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.closes.clear()
        self.highs.clear()
        self.volumes.clear()
        self.previous_fast_sma = None
        self.previous_medium_sma = None
        self.bar_index = -1
        self.last_sell_bar = 0
        self.entry_order_id = None
        self._exit_pending = False
