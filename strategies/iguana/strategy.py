from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "iguana"


class IguanaConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """4-day trend follower adapted from Senpi's Iguana macro index strategy.

    The legacy ``notional_fraction`` of the account balance is replaced by
    managed sizing: ``initial_capital * leverage * order_fraction`` is the
    target opening notional, capped by Runtime current equity and exposure.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "4-HOUR-LAST-INTERNAL"
    trend_lookback_bars: PositiveInt = 24
    min_trend_pct: PositiveFloat = 1.5
    strong_trend_pct: PositiveFloat = 4.0
    min_score: PositiveFloat = 4.0
    volume_lookback: PositiveInt = 6
    volume_rising_pct: PositiveFloat = 15.0
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 10
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.79


def _trend_strength(closes: list[float], lookback: int) -> float | None:
    if len(closes) <= lookback:
        return None
    ref = closes[-(lookback + 1)]
    latest = closes[-1]
    if ref <= 0:
        return None
    return ((latest - ref) / ref) * 100.0


def _trend_direction(strength: float | None, min_pct: float) -> str | None:
    if strength is None or abs(strength) < min_pct:
        return None
    return "LONG" if strength > 0 else "SHORT"


def _volume_trend(volumes: list[float], lookback: int) -> float:
    if len(volumes) < lookback:
        return 0.0
    recent_slice = volumes[-lookback:]
    half = lookback // 2
    if half <= 0:
        return 0.0
    recent = sum(recent_slice[-half:]) / half
    earlier = sum(recent_slice[:half]) / half
    if earlier <= 0:
        return 0.0
    return ((recent - earlier) / earlier) * 100.0


class Iguana(Strategy):
    """4-day trend follower ported from Senpi's Iguana index strategy.

    Computes percentage change over the last ``trend_lookback_bars`` 4-hour
    bars, scores trend strength and rising volume, and enters in the trend
    direction. Positions exit when the trend reverses past the minimum floor,
    or when a completed signal bar trades through ``stop_loss_pct`` from the
    actual average fill price (latched reduce-only close until flat).
    """

    def __init__(self, config: IguanaConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type, self.composite_bar_type = self._resolve_bar_type(config.signal_bar_spec)
        history_len = max(config.trend_lookback_bars + 2, config.volume_lookback + 1)
        self._closes: deque[float] = deque(maxlen=history_len)
        self._volumes: deque[float] = deque(maxlen=history_len)

    def _resolve_bar_type(self, bar_spec: str) -> tuple[BarType, BarType | None]:
        requested = BarType.from_str(f"{self.config.instrument_id}-{bar_spec}")
        if self.config.bar_type.spec.timedelta == requested.spec.timedelta:
            return self.config.bar_type, None

        source_spec = str(self.config.bar_type).removeprefix(f"{self.config.instrument_id}-")
        source_prefix, _, source_origin = source_spec.rsplit("-", 2)
        composite = BarType.from_str(f"{requested}@{source_prefix}-{source_origin}")
        return requested, composite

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

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and self._is_signal_bar(data):
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None or not self._is_signal_bar(bar):
            return

        self._append_bar(bar)
        # Risk exit runs before readiness and pending-order checks.
        current_side = self._current_side()
        if self._exit_pending or self._stop_breached(bar, current_side):
            self._latch_risk_exit(current_side)
            return
        if len(self._closes) <= self.config.trend_lookback_bars:
            return
        if self._has_pending_orders():
            return

        strength = _trend_strength(list(self._closes), self.config.trend_lookback_bars)
        direction = _trend_direction(strength, self.config.min_trend_pct)
        score = self._entry_score(strength)

        if current_side == 1:
            if direction == "SHORT" or direction is None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if current_side == -1:
            if direction == "LONG" or direction is None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if direction is None or score < self.config.min_score:
            return

        close = bar.close.as_double()
        if direction == "LONG":
            self._enter(OrderSide.BUY, close)
        elif self.config.allow_short and direction == "SHORT":
            self._enter(OrderSide.SELL, close)

    def _append_bar(self, bar: Bar) -> None:
        self._closes.append(bar.close.as_double())
        self._volumes.append(bar.volume.as_double())

    def _entry_score(self, strength: float | None) -> float:
        if strength is None:
            return 0.0

        score = 3.0
        if abs(strength) >= self.config.strong_trend_pct:
            score += 2.0
        if _volume_trend(list(self._volumes), self.config.volume_lookback) > self.config.volume_rising_pct:
            score += 1.0
        return score

    def _current_side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _average_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _stop_breached(self, bar: Bar, current_side: int) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100.

        Also covers a restart: the stop is rebuilt from ``avg_px_open`` of the
        open position; an open position without a readable average fails closed.
        """
        if current_side == 0:
            return False
        average = self._average_entry()
        if average is None or average <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if current_side == 1:
            return bar.low.as_double() * 100.0 <= average * (100.0 - pct)
        return bar.high.as_double() * 100.0 >= average * (100.0 + pct)

    def _latch_risk_exit(self, current_side: int) -> None:
        """Cancel orders and keep closing until actually flat with no pending orders."""
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if current_side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _enter(self, side: OrderSide, price: float) -> None:
        assert self.instrument is not None
        quantity = self._position_quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _position_quantity(self, price: float):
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
        if self.composite_bar_type is not None:
            self.unsubscribe_bars(self.composite_bar_type)
        else:
            self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._closes.clear()
        self._volumes.clear()
