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
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rb-obv-coppock-cmo-strategy"


def stop_loss_hit(avg_entry: float | None, low: float, pct: float) -> bool:
    """Long percent stop from the actual average fill; a position without one fails closed.

    Compared scaled by 100 so a touch exactly at the level is not lost to float rounding.
    """
    if avg_entry is None or avg_entry <= 0.0:
        return True
    return low * 100.0 <= avg_entry * (100.0 - pct)

def chande_momentum(gains: list[float], losses: list[float]) -> float:
    """Return CMO from equally sized gain and loss windows."""
    gain_sum = sum(gains)
    loss_sum = sum(losses)
    total = gain_sum + loss_sum
    if total == 0.0:
        return 0.0
    return 100.0 * (gain_sum - loss_sum) / total


def weighted_moving_average(values: list[float]) -> float:
    """Return a linearly weighted average with the newest value weighted most."""
    if not values:
        raise ValueError("values must not be empty")
    denominator = len(values) * (len(values) + 1) / 2
    return sum(weight * value for weight, value in enumerate(values, start=1)) / denominator


def trade_signal(
    *,
    obv: float,
    previous_obv: float,
    coppock: float,
    previous_coppock: float,
    cmo: float,
    cmo_buy_threshold: int,
    cmo_sell_threshold: int,
) -> tuple[bool, bool]:
    """Return the Pine-compatible buy and sell conditions for one closed bar."""
    buy = (
        obv > previous_obv
        and coppock > 0.0
        and coppock > previous_coppock
        and cmo > cmo_buy_threshold
    )
    sell = (
        obv < previous_obv
        and coppock < 0.0
        and coppock < previous_coppock
        and cmo < cmo_sell_threshold
    )
    return buy, sell


def decide_action(*, buy_signal: bool, sell_signal: bool, is_long: bool) -> str | None:
    """Map Pine's long-only entry and close calls to a single bar action."""
    if sell_signal and is_long:
        return "exit_long"
    if buy_signal and not is_long:
        return "enter_long"
    return None


class _IndicatorState:
    """Maintain bar-close OBV, Coppock, and CMO values without look-ahead."""

    def __init__(
        self,
        *,
        cmo_period: int,
        coppock_long: int,
        coppock_short: int,
        coppock_wma: int,
        cmo_buy_threshold: int,
        cmo_sell_threshold: int,
    ) -> None:
        self.cmo_period = cmo_period
        self.coppock_long = coppock_long
        self.coppock_short = coppock_short
        self.coppock_wma = coppock_wma
        self.cmo_buy_threshold = cmo_buy_threshold
        self.cmo_sell_threshold = cmo_sell_threshold
        self.closes: deque[float] = deque(maxlen=max(coppock_long, coppock_short) + 1)
        self.gains: deque[float] = deque(maxlen=cmo_period)
        self.losses: deque[float] = deque(maxlen=cmo_period)
        self.coppock_inputs: deque[float] = deque(maxlen=coppock_wma)
        self.obv = 0.0
        self.previous_coppock: float | None = None

    def update(self, close: float, volume: float) -> tuple[bool, bool] | None:
        """Consume a completed bar and return signals once all windows are ready."""
        previous_close = self.closes[-1] if self.closes else None
        previous_obv = self.obv
        if previous_close is not None:
            change = close - previous_close
            self.gains.append(max(change, 0.0))
            self.losses.append(max(-change, 0.0))
            if change > 0.0:
                self.obv += volume
            elif change < 0.0:
                self.obv -= volume

        self.closes.append(close)
        if len(self.closes) <= max(self.coppock_long, self.coppock_short):
            return None

        long_base = self.closes[-1 - self.coppock_long]
        short_base = self.closes[-1 - self.coppock_short]
        if long_base <= 0.0 or short_base <= 0.0:
            return None
        roc_long = 100.0 * (close - long_base) / long_base
        roc_short = 100.0 * (close - short_base) / short_base
        self.coppock_inputs.append(roc_long + roc_short)
        if len(self.coppock_inputs) < self.coppock_wma or len(self.gains) < self.cmo_period:
            return None

        coppock = weighted_moving_average(list(self.coppock_inputs))
        cmo = chande_momentum(list(self.gains), list(self.losses))
        if self.previous_coppock is None:
            self.previous_coppock = coppock
            return None
        result = trade_signal(
            obv=self.obv,
            previous_obv=previous_obv,
            coppock=coppock,
            previous_coppock=self.previous_coppock,
            cmo=cmo,
            cmo_buy_threshold=self.cmo_buy_threshold,
            cmo_sell_threshold=self.cmo_sell_threshold,
        )
        self.previous_coppock = coppock
        return result

    def reset(self) -> None:
        """Clear all accumulated indicator values."""
        self.closes.clear()
        self.gains.clear()
        self.losses.clear()
        self.coppock_inputs.clear()
        self.obv = 0.0
        self.previous_coppock = None


class RbObvCoppockCmoStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the RB OBV, Coppock, and CMO long strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    cmo_period: PositiveInt = 14
    coppock_long: PositiveInt = 14
    coppock_short: PositiveInt = 11
    coppock_wma: PositiveInt = 10
    cmo_buy_threshold: int = 50
    cmo_sell_threshold: int = -50
    stop_loss_pct: PositiveFloat = 8.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class RbObvCoppockCmoStrategy(Strategy):
    """Enter long on aligned OBV, Coppock, and CMO strength and exit on weakness.

    Changelog 2026-09-26: Strategy Refactor V3. One long position sized by the
    shared managed capital-fraction decision against the Runtime exposure
    snapshot (``order_fraction`` 1.0 of initial capital x leverage 1 replaces the
    full free-balance ``notional_fraction`` 1.0; entries are rejected while
    current equity is below the target notional). Added ``stop_loss_pct`` loss
    exit from the actual average fill on completed bars; it, or a position
    without an average entry (e.g. after a restart), cancels open orders and
    latches reduce-only closes until flat.
    """

    def __init__(self, config: RbObvCoppockCmoStrategyConfig) -> None:
        super().__init__(config)
        self._validate_config()
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self._indicators = _IndicatorState(
            cmo_period=config.cmo_period,
            coppock_long=config.coppock_long,
            coppock_short=config.coppock_short,
            coppock_wma=config.coppock_wma,
            cmo_buy_threshold=config.cmo_buy_threshold,
            cmo_sell_threshold=config.cmo_sell_threshold,
        )

    def _validate_config(self) -> None:
        if self.config.cmo_buy_threshold <= self.config.cmo_sell_threshold:
            raise ValueError("cmo_buy_threshold must exceed cmo_sell_threshold")
        if self.config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if self.config.order_fraction > self.config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= self.config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        required_bars = max(self.config.cmo_period, self.config.coppock_long) + self.config.coppock_wma + 1
        required = self.config.bar_type.spec.timedelta * required_bars
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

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
            self._update_indicators(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        signals = self._update_indicators(bar)
        if self._exit_pending or (
            not self.portfolio.is_flat(self.config.instrument_id) and self._stop_required(bar)
        ):
            self._latch_exit()
            return
        if signals is None or self._has_pending_orders():
            return
        buy_signal, sell_signal = signals
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        action = decide_action(
            buy_signal=buy_signal,
            sell_signal=sell_signal,
            is_long=is_long,
        )
        if action == "exit_long":
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif action == "enter_long":
            self._enter_long(bar.close.as_double())

    def _update_indicators(self, bar: Bar) -> tuple[bool, bool] | None:
        return self._indicators.update(bar.close.as_double(), bar.volume.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
        """Use the Runtime snapshot; never assume flat equity or zero reservations."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            reserved = snapshot.reserved_open_order_exposure
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=reserved,
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None
                    else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None
                    else None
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
                "reserved_open_order_exposure": reserved,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def _stop_required(self, bar: Bar) -> bool:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        avg = float(positions[0].avg_px_open) if positions else None
        return stop_loss_hit(avg, bar.low.as_double(), float(self.config.stop_loss_pct))

    def _latch_exit(self) -> None:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
        instrument_id = self.config.instrument_id
        self._exit_pending = True
        self.cancel_all_orders(instrument_id)
        if not self.portfolio.is_flat(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)
        self._indicators.reset()

    def on_reset(self) -> None:
        self._indicators.reset()
        self._exit_pending = False
