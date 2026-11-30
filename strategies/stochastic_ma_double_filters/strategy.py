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
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class _Ema:
    """Incremental EMA with Pine-compatible first-value initialization."""

    def __init__(self, period: int) -> None:
        self._alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        if self.value is None:
            self.value = value
        else:
            self.value += self._alpha * (value - self.value)
        return self.value

    def reset(self) -> None:
        self.value = None


class _SignalState:
    """Calculate completed-bar entry and exit conditions from the FMZ source."""

    def __init__(
        self,
        *,
        stoch_length: int,
        smooth_k: int,
        smooth_d: int,
        ema_period: int,
        lookback_bars: int,
        oversold_threshold: float,
        exit_k_threshold: float,
        stop_loss_percent: float,
        stop_loss_leverage: float,
    ) -> None:
        self._highs: deque[float] = deque(maxlen=stoch_length)
        self._lows: deque[float] = deque(maxlen=stoch_length)
        self._raw_k: deque[float] = deque(maxlen=smooth_k)
        self._k_values: deque[float] = deque(maxlen=smooth_d)
        self._closes: deque[float] = deque(maxlen=lookback_bars + 1)
        self._stoch_length = stoch_length
        self._smooth_k = smooth_k
        self._smooth_d = smooth_d
        self._lookback_bars = lookback_bars
        self._oversold_threshold = oversold_threshold
        self._exit_k_threshold = exit_k_threshold
        self._stop_loss_fraction = stop_loss_percent / 100.0 * stop_loss_leverage
        self._ema = _Ema(ema_period)
        self._previous_close: float | None = None
        self._previous_ema: float | None = None

    def update(
        self,
        *,
        high: float,
        low: float,
        close: float,
        position_avg_price: float | None = None,
    ) -> tuple[bool, bool, bool]:
        """Return entry, filtered EMA exit, and fixed stop exit conditions."""
        ema = self._ema.update(close)
        crossed_under = (
            self._previous_close is not None
            and self._previous_ema is not None
            and self._previous_close >= self._previous_ema
            and close < ema
        )
        self._previous_close = close
        self._previous_ema = ema

        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < self._stoch_length:
            return False, False, self._stop_hit(close, position_avg_price)

        highest = max(self._highs)
        lowest = min(self._lows)
        raw_k = 0.0 if highest <= lowest else 100.0 * (close - lowest) / (highest - lowest)
        self._raw_k.append(raw_k)
        if len(self._raw_k) < self._smooth_k:
            return False, False, self._stop_hit(close, position_avg_price)

        k = sum(self._raw_k) / self._smooth_k
        self._k_values.append(k)
        if len(self._k_values) < self._smooth_d:
            return False, False, self._stop_hit(close, position_avg_price)

        d = sum(self._k_values) / self._smooth_d
        has_lookback = len(self._closes) > self._lookback_bars
        entry = has_lookback and k > d and k <= self._oversold_threshold and close >= self._closes[0]
        ema_exit = crossed_under and k >= self._exit_k_threshold
        return entry, ema_exit, self._stop_hit(close, position_avg_price)

    def _stop_hit(self, close: float, position_avg_price: float | None) -> bool:
        if position_avg_price is None:
            return False
        return close < position_avg_price * (1.0 - self._stop_loss_fraction)

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._raw_k.clear()
        self._k_values.clear()
        self._closes.clear()
        self._ema.reset()
        self._previous_close = None
        self._previous_ema = None


STRATEGY_SLUG = "stochastic-ma-double-filters"


class StochasticMaDoubleFiltersConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    stoch_length: PositiveInt = 21
    stop_loss_percent: PositiveFloat = 13.0
    stop_loss_leverage: PositiveFloat = 1.0
    lookback_bars: PositiveInt = 2
    exit_k_threshold: PositiveFloat = 65.0
    oversold_threshold: PositiveFloat = 25.0
    smooth_k: PositiveInt = 6
    smooth_d: PositiveInt = 4
    ema_period: PositiveInt = 38
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class StochasticMaDoubleFilters(Strategy):
    """Long-only Stochastic entry with filtered EMA and percentage exits.

    Managed runtime (Strategy Refactor V3): the single long entry goes only through the
    shared capital-fraction decision with the Runtime exposure snapshot (replacing the
    account-balance ``notional_fraction`` 1.0). The source percent stop (close below the
    actual average entry by ``stop_loss_percent`` x ``stop_loss_leverage``) and a net long
    without a strategy position record cancel orders and latch reduce-only closes until
    flat with nothing pending; no entry on that path.
    """

    def __init__(self, config: StochasticMaDoubleFiltersConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.stop_loss_percent * config.stop_loss_leverage >= 100.0:
            raise ValueError("effective stop loss must be below 100 percent")
        if config.stop_loss_percent < 0.1 or config.stop_loss_leverage < 0.01:
            raise ValueError("stop_loss_percent must be >= 0.1 and stop_loss_leverage >= 0.01")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._signals = _SignalState(
            stoch_length=int(config.stoch_length),
            smooth_k=int(config.smooth_k),
            smooth_d=int(config.smooth_d),
            ema_period=int(config.ema_period),
            lookback_bars=int(config.lookback_bars),
            oversold_threshold=float(config.oversold_threshold),
            exit_k_threshold=float(config.exit_k_threshold),
            stop_loss_percent=float(config.stop_loss_percent),
            stop_loss_leverage=float(config.stop_loss_leverage),
        )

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
        if self._exit_pending and self._latch_exit(
            self.portfolio.is_net_long(self.config.instrument_id),
        ):
            return
        if self._has_pending():
            return
        self._advance(bar, trade=True)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool]:
        is_long = self.portfolio.is_net_long(self.config.instrument_id) if trade else False
        avg_price = self._position_avg_price() if is_long else None
        conditions = self._signals.update(
            high=bar.high.as_double(),
            low=bar.low.as_double(),
            close=bar.close.as_double(),
            position_avg_price=avg_price,
        )
        if not trade:
            return conditions
        entry, ema_exit, stop_exit = conditions
        if is_long and (stop_exit or avg_price is None or avg_price <= 0.0):
            # Source stop, or a net long without a strategy position record (restart).
            self._latch_exit(True)
        elif is_long and ema_exit:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not is_long and entry:
            self._enter(OrderSide.BUY, bar.close.as_double())
        return conditions

    def _position_avg_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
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

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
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

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._signals.reset()
        self._exit_pending = False
