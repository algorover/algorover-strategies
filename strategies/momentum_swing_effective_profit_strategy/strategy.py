from __future__ import annotations

from collections import deque
from dataclasses import dataclass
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
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "momentum-swing-effective-profit-strategy"
MIN_STOP_LOSS_MULTIPLIER = 0.01


@dataclass(frozen=True)
class SignalSnapshot:
    """Signals and indicator values produced by one completed source bar."""

    buy: bool
    sell: bool
    a1: bool
    a2: bool
    a3: bool
    xg: bool
    weekly_slope: bool
    trend_sma: float | None
    exit_ema: float


def protective_exit(
    *,
    open_price: float,
    high: float,
    low: float,
    entry_price: float,
    stop_loss_multiplier: float,
    take_profit_multiplier: float,
) -> str | None:
    """Return the first protective level reached along Pine's assumed bar path."""
    stop_price = entry_price * stop_loss_multiplier
    take_profit_price = entry_price * take_profit_multiplier
    stop_hit = low <= stop_price
    take_profit_hit = high >= take_profit_price
    if stop_hit and take_profit_hit:
        # TradingView assumes the bar first visits the extreme nearest its open.
        return "take_profit" if high - open_price < open_price - low else "stop_loss"
    if stop_hit:
        return "stop_loss"
    if take_profit_hit:
        return "take_profit"
    return None


class MomentumSignalState:
    """Incrementally reproduce the completed-bar Pine indicator expressions."""

    def __init__(
        self,
        *,
        trend_sma_period: int,
        volume_lookback: int,
        fast_ema_period: int,
        ratio_sma_period: int,
        slope_sma_period: int,
        slope_lookback: int,
        exit_ema_period: int,
        wick_ratio_limit: float,
        high_momentum_ratio: float,
        close_momentum_ratio: float,
    ) -> None:
        self.trend_sma_period = trend_sma_period
        self.volume_lookback = volume_lookback
        self.fast_ema_period = fast_ema_period
        self.ratio_sma_period = ratio_sma_period
        self.slope_sma_period = slope_sma_period
        self.slope_lookback = slope_lookback
        self.exit_ema_period = exit_ema_period
        self.wick_ratio_limit = wick_ratio_limit
        self.high_momentum_ratio = high_momentum_ratio
        self.close_momentum_ratio = close_momentum_ratio
        self._closes: deque[float] = deque(maxlen=max(trend_sma_period, slope_sma_period))
        self._volumes: deque[float] = deque(maxlen=volume_lookback)
        self._ratios: deque[float] = deque(maxlen=ratio_sma_period)
        self._slope_smas: deque[float] = deque(maxlen=slope_lookback + 1)
        self._previous_close: float | None = None
        self._previous_volume: float | None = None
        self._previous_prior_volume_high: float | None = None
        self._previous_ratio: float | None = None
        self._previous_ratio_sma: float | None = None
        self._fast_ema: float | None = None
        self._exit_ema: float | None = None

    @staticmethod
    def _ema(previous: float | None, value: float, period: int) -> float:
        """Return Pine-compatible recursive EMA output for one value."""
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    def update(
        self,
        *,
        open_price: float,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> SignalSnapshot:
        """Consume one completed bar and return its source-equivalent signals."""
        previous_close = self._previous_close
        a1 = bool(
            previous_close is not None
            and high / close < self.wick_ratio_limit
            and open_price / low < self.wick_ratio_limit
            and high / previous_close > self.high_momentum_ratio
        )
        a2 = bool(
            close / open_price > self.close_momentum_ratio
            or (
                previous_close is not None
                and close / previous_close > self.close_momentum_ratio
            )
        )

        prior_volume_high = max(self._volumes) if len(self._volumes) == self.volume_lookback else None
        a3 = bool(
            prior_volume_high is not None
            and self._previous_volume is not None
            and self._previous_prior_volume_high is not None
            and volume > prior_volume_high
            and self._previous_volume <= self._previous_prior_volume_high
        )
        self._volumes.append(volume)
        self._previous_volume = volume
        self._previous_prior_volume_high = prior_volume_high

        self._fast_ema = self._ema(self._fast_ema, close, self.fast_ema_period)
        ratio = close / self._fast_ema
        self._ratios.append(ratio)
        ratio_sma = (
            sum(self._ratios) / self.ratio_sma_period
            if len(self._ratios) == self.ratio_sma_period
            else None
        )
        xg = bool(
            ratio_sma is not None
            and self._previous_ratio is not None
            and self._previous_ratio_sma is not None
            and ratio > ratio_sma
            and self._previous_ratio <= self._previous_ratio_sma
        )
        self._previous_ratio = ratio
        self._previous_ratio_sma = ratio_sma

        self._closes.append(close)
        trend_sma = (
            sum(list(self._closes)[-self.trend_sma_period :]) / self.trend_sma_period
            if len(self._closes) >= self.trend_sma_period
            else None
        )
        slope_sma = (
            sum(list(self._closes)[-self.slope_sma_period :]) / self.slope_sma_period
            if len(self._closes) >= self.slope_sma_period
            else None
        )
        if slope_sma is not None:
            self._slope_smas.append(slope_sma)
        weekly_slope = bool(
            len(self._slope_smas) == self.slope_lookback + 1
            and self._slope_smas[-1] > self._slope_smas[0]
        )

        self._exit_ema = self._ema(self._exit_ema, close, self.exit_ema_period)
        above_trend = trend_sma is not None and close > trend_sma
        buy = bool((a1 and above_trend) or (a2 and a3 and xg and above_trend and weekly_slope))
        sell = close < self._exit_ema
        self._previous_close = close
        return SignalSnapshot(
            buy=buy,
            sell=sell,
            a1=a1,
            a2=a2,
            a3=a3,
            xg=xg,
            weekly_slope=weekly_slope,
            trend_sma=trend_sma,
            exit_ema=self._exit_ema,
        )


class MomentumSwingEffectiveProfitStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the long-only daily momentum strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    trend_sma_period: PositiveInt = 60
    volume_lookback: PositiveInt = 60
    fast_ema_period: PositiveInt = 5
    ratio_sma_period: PositiveInt = 9
    slope_sma_period: PositiveInt = 50
    slope_lookback: PositiveInt = 4
    exit_ema_period: PositiveInt = 10
    wick_ratio_limit: PositiveFloat = 1.03
    high_momentum_ratio: PositiveFloat = 1.06
    close_momentum_ratio: PositiveFloat = 1.05
    stop_loss_multiplier: PositiveFloat = 0.5
    take_profit_multiplier: PositiveFloat = 1.3
    start_time_ns: int = 1_779_321_600_000_000_000
    warmup_days: PositiveInt = 64
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00074


class MomentumSwingEffectiveProfitStrategy(Strategy):
    """Trade the FMZ long momentum signal with its three exit mechanisms.

    Managed runtime contract: every opening is sized by the shared capital-fraction
    decision against the Runtime exposure snapshot. The source stop-loss and
    take-profit multipliers are measured from the actual average entry
    (``avg_px_open``), so they survive a restart; a net position without a strategy
    position record is closed rather than held unprotected. Exits latch: cancel open
    orders and keep closing reduce-only until actually flat.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and exit latch.
    """

    def __init__(self, config: MomentumSwingEffectiveProfitStrategyConfig) -> None:
        super().__init__(config)
        if config.wick_ratio_limit <= 1.0:
            raise ValueError("wick_ratio_limit must be greater than 1")
        if config.high_momentum_ratio <= 1.0 or config.close_momentum_ratio <= 1.0:
            raise ValueError("momentum ratios must be greater than 1")
        if not MIN_STOP_LOSS_MULTIPLIER <= config.stop_loss_multiplier < 1.0:
            raise ValueError(
                f"stop_loss_multiplier must be in [{MIN_STOP_LOSS_MULTIPLIER}, 1)",
            )
        if config.take_profit_multiplier <= 1.0:
            raise ValueError("take_profit_multiplier must be greater than 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        self.instrument: Instrument | None = None
        self._signals = MomentumSignalState(
            trend_sma_period=config.trend_sma_period,
            volume_lookback=config.volume_lookback,
            fast_ema_period=config.fast_ema_period,
            ratio_sma_period=config.ratio_sma_period,
            slope_sma_period=config.slope_sma_period,
            slope_lookback=config.slope_lookback,
            exit_ema_period=config.exit_ema_period,
            wick_ratio_limit=config.wick_ratio_limit,
            high_momentum_ratio=config.high_momentum_ratio,
            close_momentum_ratio=config.close_momentum_ratio,
        )
        self._exit_pending = False

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, submit_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, submit_orders=True)

    def _process_bar(self, bar: Bar, *, submit_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        snapshot = self._signals.update(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            volume=bar.volume.as_double(),
        )
        if not submit_orders or bar.ts_event <= self.config.start_time_ns:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_position = is_long or self.portfolio.is_net_short(self.config.instrument_id)
        exit_now = False
        if in_position and not self._exit_pending:
            entry_price = self._avg_entry()
            if entry_price <= 0.0:
                # Net position without a strategy position record: do not hold it unprotected.
                exit_now = True
            else:
                exit_reason = protective_exit(
                    open_price=open_price,
                    high=high,
                    low=low,
                    entry_price=entry_price,
                    stop_loss_multiplier=self.config.stop_loss_multiplier,
                    take_profit_multiplier=self.config.take_profit_multiplier,
                )
                exit_now = exit_reason is not None or snapshot.sell
        if self._exit_pending or exit_now:
            if self._latch_exit(in_position):
                return
            in_position = False
        if in_position or self._has_pending():
            return
        if snapshot.buy:
            self._enter_long(close)

    def _enter_long(self, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _avg_entry(self) -> float:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return 0.0
        return float(positions[0].avg_px_open)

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
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
