from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "kestrel"


class KestrelConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Volatility-regime switch between momentum and band mean reversion."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    volatility_period: PositiveInt = 180
    rank_period: PositiveInt = 720
    calm_percentile: PositiveFloat = 0.4
    stressed_percentile: PositiveFloat = 0.6
    momentum_lookback: PositiveInt = 42
    bollinger_period: PositiveInt = 20
    bollinger_k: PositiveFloat = 2.0
    allow_short: bool = True
    warmup_days: PositiveInt = 10
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.95
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class Kestrel(Strategy):
    """Pick the module that suits the current volatility regime.

    Realized volatility is ranked against its own recent history. In the calm
    lower tail, trends persist and the strategy simply holds the sign of the
    ``momentum_lookback`` return. In the stressed upper tail, moves overshoot
    and it fades Bollinger extremes back toward the mean instead. Between the
    two thresholds no module has an edge worth its fees, so it stands aside.
    The regime, not a price level, decides which behaviour is active.

    Strategy Refactor V3: the source ``notional_fraction`` 0.95 of account balance maps
    to ``order_fraction`` 0.95 at venue leverage 1 with a 1.0 envelope; every opening
    goes through the shared managed capital-fraction decision with the Runtime exposure
    snapshot. A change of side still flattens first and opens on a later signal bar. The
    added ``stop_loss_pct`` (not in the source) closes when a completed signal bar
    breaches that distance from the actual average entry (so it also covers a restart);
    a net position without a strategy position record is closed. Risk exits latch until
    flat with nothing pending.
    """

    def __init__(self, config: KestrelConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self.bollinger = BollingerBands(config.bollinger_period, config.bollinger_k)
        self._returns: deque[float] = deque(maxlen=config.volatility_period)
        self._volatility_history: deque[float] = deque(maxlen=config.rank_period)
        self._closes: deque[float] = deque(maxlen=config.momentum_lookback + 1)
        self._prev_close: float | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return

        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def _is_signal_bar(self, bar: Bar) -> bool:
        if bar.bar_type == self.signal_bar_type:
            return True
        return self.composite_bar_type is not None and bar.bar_type == self.composite_bar_type

    def _update_state(self, close: float) -> None:
        self.bollinger.update_raw(close, close, close)
        self._closes.append(close)
        if self._prev_close is not None and self._prev_close > 0.0:
            self._returns.append(close / self._prev_close - 1.0)
            if len(self._returns) == self._returns.maxlen:
                mean = sum(self._returns) / len(self._returns)
                variance = sum((r - mean) ** 2 for r in self._returns) / (len(self._returns) - 1)
                self._volatility_history.append(variance**0.5)
        self._prev_close = close

    def _volatility_rank(self) -> float | None:
        if len(self._volatility_history) < self._volatility_history.maxlen:
            return None
        current = self._volatility_history[-1]
        below = sum(1 for value in self._volatility_history if value <= current)
        return below / len(self._volatility_history)

    def _momentum(self) -> float | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        past = self._closes[0]
        if past <= 0.0:
            return None
        return self._closes[-1] / past - 1.0

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._update_state(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if not self._is_signal_bar(bar) or self.instrument is None:
            return

        close = bar.close.as_double()
        self._update_state(close)
        if not self.bollinger.initialized:
            return
        in_long = self.portfolio.is_net_long(self.config.instrument_id)
        in_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = in_long or in_short
        risk_hit = in_position and self._risk_exit_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=in_long,
        )
        if self._exit_pending or risk_hit:
            if self._latch_exit(in_position):
                return
            in_long = in_short = False
        if self._has_pending():
            return

        rank = self._volatility_rank()
        momentum = self._momentum()
        if rank is None or momentum is None:
            return

        if rank < self.config.calm_percentile:
            target = 1 if momentum > 0.0 else -1
        elif rank > self.config.stressed_percentile:
            if close < self.bollinger.lower:
                target = 1
            elif close > self.bollinger.upper:
                target = -1
            elif (in_long and close >= self.bollinger.middle) or (
                in_short and close <= self.bollinger.middle
            ):
                target = 0
            else:
                target = 1 if in_long else -1 if in_short else 0
        else:
            target = 0

        if not self.config.allow_short and target == -1:
            target = 0

        if target == 0:
            if in_long or in_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (target == 1 and in_long) or (target == -1 and in_short):
            return
        if in_long or in_short:
            # Flatten first; the opposite side is opened on the next signal bar.
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(OrderSide.BUY if target == 1 else OrderSide.SELL, close)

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._returns.clear()
        self._volatility_history.clear()
        self._closes.clear()
        self._prev_close = None
        self._exit_pending = False
