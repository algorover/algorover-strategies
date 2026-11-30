from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.indicators import Stochastics
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "dual-pressure-quantitative-trading-strategy"


class DualPressureQuantitativeTradingStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the stochastic, volume, and EMA long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    stoch_k_period: PositiveInt = 14
    stoch_d_period: PositiveInt = 3
    overbought: float = 80.0
    oversold: float = 20.0
    fast_ema_period: PositiveInt = 14
    slow_ema_period: PositiveInt = 23
    trend_ema_period: PositiveInt = 40
    volume_period: PositiveInt = 20
    volume_factor: PositiveFloat = 1.8
    stop_loss_pct: PositiveFloat = 6.0
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


def _crossed_over(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly above the right series."""

    return previous_left <= previous_right and left > right


def _crossed_under(previous_left: float, previous_right: float, left: float, right: float) -> bool:
    """Return whether the left series crossed strictly below the right series."""

    return previous_left >= previous_right and left < right


def _source_signals(
    *,
    previous_k: float,
    previous_d: float,
    prior_k: float,
    prior_d: float,
    k: float,
    d: float,
    previous_fast_ema: float,
    previous_slow_ema: float,
    fast_ema: float,
    slow_ema: float,
    open_price: float,
    close_price: float,
    volume: float,
    average_volume: float,
    oversold: float,
    overbought: float,
    volume_factor: float,
    was_in_middle_zone: bool,
) -> tuple[bool, bool]:
    """Return the raw ``(buy, sell)`` pair defined by the Pine source."""

    growing_k = k > previous_k
    growing_d = d > previous_d
    enough_volume = average_volume > 0.0 and volume / average_volume >= volume_factor
    green_candle = close_price > open_price

    buy = (
        k <= oversold
        and d <= oversold
        and _crossed_over(previous_k, previous_d, k, d)
        and growing_k
        and growing_d
        and green_candle
        and enough_volume
    )
    buy = buy or (
        growing_k
        and growing_d
        and enough_volume
        and green_candle
        and _crossed_over(prior_k, prior_d, previous_k, previous_d)
    )
    buy = buy or (
        _crossed_over(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
        and fast_ema > previous_fast_ema
        and slow_ema > previous_slow_ema
        and green_candle
    )

    sell = k <= oversold and d <= oversold and was_in_middle_zone
    sell = sell or _crossed_under(previous_fast_ema, previous_slow_ema, fast_ema, slow_ema)
    sell = sell or (
        _crossed_under(previous_k, previous_d, k, d)
        and previous_k >= overbought
        and previous_d >= overbought
        and not growing_k
        and not growing_d
        and k <= overbought
    )
    return buy, sell


class DualPressureQuantitativeTradingStrategy(Strategy):
    """Faithful bar-close port of FMZ strategy 430833.

    The source opens long positions only. It evaluates signals and the fixed
    entry-bar stop at each one-hour bar close, then closes the full position.

    The single opening order goes through the shared managed capital-fraction
    decision with the Runtime exposure snapshot and is submitted only while flat.
    Every exit (source signal or the source close-below-stop check) cancels open
    orders and closes reduce-only, latching until actually flat with nothing
    pending; a net position without an entry record is closed the same way.

    Changelog 2026-09-25: Strategy Refactor V3 managed sizing, exit latch, and
    positive stop_loss_pct bound.
    """

    def __init__(self, config: DualPressureQuantitativeTradingStrategyConfig) -> None:
        super().__init__(config)
        if not 0.0 <= config.oversold <= 100.0:
            raise ValueError("oversold must be between 0 and 100")
        if not 0.0 <= config.overbought <= 100.0:
            raise ValueError("overbought must be between 0 and 100")
        if config.oversold >= config.overbought:
            raise ValueError("oversold must be less than overbought")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")

        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.fast_ema = ExponentialMovingAverage(config.fast_ema_period)
        self.slow_ema = ExponentialMovingAverage(config.slow_ema_period)
        self.trend_ema = ExponentialMovingAverage(config.trend_ema_period)
        self.stoch = Stochastics(
            config.stoch_k_period,
            config.stoch_d_period,
            1,
            ma_type=MovingAverageType.SIMPLE,
            d_method="moving_average",
        )
        self.volume_average = SimpleMovingAverage(config.volume_period)
        self._previous_k: float | None = None
        self._previous_d: float | None = None
        self._prior_k: float | None = None
        self._prior_d: float | None = None
        self._previous_fast_ema: float | None = None
        self._previous_slow_ema: float | None = None
        self._was_in_middle_zone = False
        self._already_bought = False
        self._stop_price = 0.0
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        close_price = bar.close.as_double()
        volume = bar.volume.as_double()
        self.fast_ema.update_raw(close_price)
        self.slow_ema.update_raw(close_price)
        self.trend_ema.update_raw(close_price)
        self.stoch.update_raw(bar.high.as_double(), bar.low.as_double(), close_price)
        self.volume_average.update_raw(volume)

        if not self._indicators_ready():
            self._capture_previous_values()
            return
        assert self._previous_k is not None
        assert self._previous_d is not None
        assert self._prior_k is not None
        assert self._prior_d is not None
        assert self._previous_fast_ema is not None
        assert self._previous_slow_ema is not None

        k = self.stoch.value_k
        d = self.stoch.value_d
        in_middle_zone = (
            k > self.config.oversold * 1.75
            and k < self.config.overbought
            and d > self.config.oversold * 1.75
            and d < self.config.overbought
        )
        pre_signal_middle_state = self._was_in_middle_zone or in_middle_zone
        buy, sell = _source_signals(
            previous_k=self._previous_k,
            previous_d=self._previous_d,
            prior_k=self._prior_k,
            prior_d=self._prior_d,
            k=k,
            d=d,
            previous_fast_ema=self._previous_fast_ema,
            previous_slow_ema=self._previous_slow_ema,
            fast_ema=self.fast_ema.value,
            slow_ema=self.slow_ema.value,
            open_price=open_price,
            close_price=close_price,
            volume=volume,
            average_volume=self.volume_average.value,
            oversold=self.config.oversold,
            overbought=self.config.overbought,
            volume_factor=self.config.volume_factor,
            was_in_middle_zone=pre_signal_middle_state,
        )
        buy = buy and not self._already_bought
        self._was_in_middle_zone = (
            (not buy and pre_signal_middle_state) or in_middle_zone
        )

        if buy:
            sell = False
        elif self._already_bought:
            stop_hit = close_price < self._stop_price
            sell = (sell or stop_hit) and (self._was_in_middle_zone or stop_hit)
        else:
            sell = False

        if allow_orders:
            self._act(buy=buy, sell=sell, close_price=close_price)

        self._capture_previous_values()

    def _act(self, *, buy: bool, sell: bool, close_price: float) -> None:
        in_position = bool(
            self.portfolio.is_net_long(self.config.instrument_id)
            or self.portfolio.is_net_short(self.config.instrument_id)
        )
        if self._exit_pending:
            self._latch_exit(in_position)
            return
        if self._has_pending():
            return
        if buy:
            if not in_position:
                self._enter(close_price)
        elif sell:
            self._already_bought = False
            self._stop_price = 0.0
            self._was_in_middle_zone = False
            self._latch_exit(in_position)
        elif in_position and not self._already_bought:
            # Net position without an entry record has no stop level: exit instead.
            self._latch_exit(in_position)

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

    def _indicators_ready(self) -> bool:
        return bool(
            self.fast_ema.initialized
            and self.slow_ema.initialized
            and self.trend_ema.initialized
            and self.stoch.initialized
            and self.volume_average.initialized
            and self._previous_k is not None
            and self._previous_d is not None
            and self._prior_k is not None
            and self._prior_d is not None
            and self._previous_fast_ema is not None
            and self._previous_slow_ema is not None
        )

    def _capture_previous_values(self) -> None:
        self._prior_k = self._previous_k
        self._prior_d = self._previous_d
        if self.stoch.initialized:
            self._previous_k = self.stoch.value_k
            self._previous_d = self.stoch.value_d
        if self.fast_ema.initialized and self.slow_ema.initialized:
            self._previous_fast_ema = self.fast_ema.value
            self._previous_slow_ema = self.slow_ema.value

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, close_price: float) -> None:
        quantity = self._quantity(close_price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            )
        )
        self._already_bought = True
        self._stop_price = close_price * (1.0 - self.config.stop_loss_pct / 100.0)

    def _quantity(self, price: float):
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
        self.fast_ema.reset()
        self.slow_ema.reset()
        self.trend_ema.reset()
        self.stoch.reset()
        self.volume_average.reset()
        self._previous_k = None
        self._previous_d = None
        self._prior_k = None
        self._prior_d = None
        self._previous_fast_ema = None
        self._previous_slow_ema = None
        self._was_in_middle_zone = False
        self._already_bought = False
        self._stop_price = 0.0
        self._exit_pending = False
