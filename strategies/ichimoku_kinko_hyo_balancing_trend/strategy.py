from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta
from math import inf, nan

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
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ichimoku-kinko-hyo-balancing-trend"


class _RollingMidpoint:
    """Track the midpoint of the rolling lowest low and highest high."""

    def __init__(self, period: int) -> None:
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.value: float | None = None

    def update(self, high: float, low: float) -> None:
        self._highs.append(high)
        self._lows.append(low)
        if len(self._highs) == self._highs.maxlen:
            self.value = (max(self._highs) + min(self._lows)) / 2.0

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self.value = None


class _WilderRsi:
    """Reproduce Pine v4 RSI and expose both RSI and its underlying RS ratio."""

    def __init__(self, period: int) -> None:
        self._period = period
        self._previous_close: float | None = None
        self._seed_gains: list[float] = []
        self._seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None

    def update(self, close: float) -> None:
        if self._previous_close is None:
            self._previous_close = close
            return
        change = close - self._previous_close
        self._previous_close = close
        gain = change if change >= 0.0 else 0.0
        loss = -change if change < 0.0 else 0.0
        if self._average_gain is None or self._average_loss is None:
            self._seed_gains.append(gain)
            self._seed_losses.append(loss)
            if len(self._seed_gains) == self._period:
                self._average_gain = sum(self._seed_gains) / self._period
                self._average_loss = sum(self._seed_losses) / self._period
            return
        weight = self._period - 1
        self._average_gain = (self._average_gain * weight + gain) / self._period
        self._average_loss = (self._average_loss * weight + loss) / self._period

    @property
    def initialized(self) -> bool:
        return self._average_gain is not None and self._average_loss is not None

    @property
    def rs(self) -> float:
        assert self._average_gain is not None
        assert self._average_loss is not None
        if self._average_loss == 0.0:
            return inf if self._average_gain > 0.0 else nan
        return self._average_gain / self._average_loss

    @property
    def value(self) -> float:
        ratio = self.rs
        return 100.0 - (100.0 / (1.0 + ratio))

    def reset(self) -> None:
        self._previous_close = None
        self._seed_gains.clear()
        self._seed_losses.clear()
        self._average_gain = None
        self._average_loss = None


@dataclass(frozen=True)
class _SignalInputs:
    close: float
    tenkan: float
    kijun: float
    chikou_reference: float
    cloud_high: float
    cloud_low: float
    rsi: float
    rs: float
    high_volatility: bool


class IchimokuKinkoHyoBalancingTrendConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    tenkan_period: PositiveInt = 22
    kijun_period: PositiveInt = 60
    senkou_b_period: PositiveInt = 120
    chikou_offset: PositiveInt = 30
    senkou_offset: PositiveInt = 30
    volatility_period: PositiveInt = 2
    volatility_threshold_pct: PositiveFloat = 0.2
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.00061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.00075
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 1


class IchimokuKinkoHyoBalancingTrend(Strategy):
    """Port the executable Pine v4 Ichimoku balancing trend rules.

    The cloud and chikou comparisons intentionally use ``offset - 1`` bars,
    matching Pine history indexing rather than plot displacement. The bearish
    rule also preserves the source comparison against RS, not RSI.

    Managed runtime contract (V3): one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot (the legacy
    fixed 1 HYPE maps to order_fraction 0.00061133). A reversal closes
    reduce-only first and opens only once flat with no working orders; a
    reversal that cannot open before the next bar is dropped. The added
    ``stop_loss_pct`` is checked from the actual average fill on completed bars;
    a breach cancels orders and latches reduce-only closes until actually flat.
    """

    def __init__(self, config: IchimokuKinkoHyoBalancingTrendConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._tenkan = _RollingMidpoint(int(config.tenkan_period))
        self._kijun = _RollingMidpoint(int(config.kijun_period))
        self._senkou_b = _RollingMidpoint(int(config.senkou_b_period))
        self._rsi = _WilderRsi(14)
        self._differences: deque[float] = deque(maxlen=int(config.volatility_period))
        self._closes: deque[float] = deque(maxlen=int(config.chikou_offset))
        self._cloud: deque[tuple[float, float]] = deque(maxlen=int(config.senkou_offset))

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        inputs = self._advance(bar)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        if self._exit_pending or self._stop_breached(bar):
            self._run_exit_latch()
            return
        if inputs is None or self._has_pending():
            return
        bullish, bearish = self._evaluate_signals(inputs)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if bullish:
            if self.config.allow_long and not is_long:
                if is_short:
                    self._reverse(OrderSide.BUY, close)
                else:
                    self._enter(OrderSide.BUY, close)
            elif not self.config.allow_long and is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif bearish:
            if self.config.allow_short and not is_short:
                if is_long:
                    self._reverse(OrderSide.SELL, close)
                else:
                    self._enter(OrderSide.SELL, close)
            elif not self.config.allow_short and is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _advance(self, bar: Bar) -> _SignalInputs | None:
        return self._advance_values(
            bar.open.as_double(),
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _advance_values(
        self,
        open_price: float,
        high: float,
        low: float,
        close: float,
    ) -> _SignalInputs | None:
        self._tenkan.update(high, low)
        self._kijun.update(high, low)
        self._senkou_b.update(high, low)
        self._rsi.update(close)
        denominator = (close + open_price) / 2.0
        difference = abs((close - open_price) / denominator * 100.0) if denominator else nan
        self._differences.append(difference)
        self._closes.append(close)

        if self._tenkan.value is None or self._kijun.value is None or self._senkou_b.value is None:
            return None
        senkou_a = (self._tenkan.value + self._kijun.value) / 2.0
        self._cloud.append((senkou_a, self._senkou_b.value))
        if (
            not self._rsi.initialized
            or len(self._differences) < self._differences.maxlen
            or len(self._closes) < self._closes.maxlen
            or len(self._cloud) < self._cloud.maxlen
        ):
            return None
        historical_a, historical_b = self._cloud[0]
        moving_average = sum(self._differences) / len(self._differences)
        return _SignalInputs(
            close=close,
            tenkan=self._tenkan.value,
            kijun=self._kijun.value,
            chikou_reference=self._closes[0],
            cloud_high=max(historical_a, historical_b),
            cloud_low=min(historical_a, historical_b),
            rsi=self._rsi.value,
            rs=self._rsi.rs,
            high_volatility=moving_average > self.config.volatility_threshold_pct,
        )

    @staticmethod
    def _evaluate_signals(inputs: _SignalInputs) -> tuple[bool, bool]:
        bullish = (
            inputs.tenkan > inputs.kijun
            and inputs.close > inputs.chikou_reference
            and inputs.close > inputs.cloud_high
            and inputs.rsi > 50.0
            and inputs.high_volatility
        )
        bearish = (
            inputs.tenkan < inputs.kijun
            and inputs.close < inputs.chikou_reference
            and inputs.close < inputs.cloud_low
            and inputs.rs < 50.0
            and inputs.high_volatility
        )
        return bullish, bearish

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    # ------------------------------------------------------------ V3 order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(
            self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)
        ) + list(self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id))

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ V3 risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        instrument_id = self.config.instrument_id
        self.cancel_all_orders(instrument_id)
        if self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id):
            self.close_all_positions(instrument_id, reduce_only=True)
        elif not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._open_orders():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # ------------------------------------------------------------ V3 openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._open_orders():
            return
        self._pending_reversal = None
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
        """Size one opening from the Runtime snapshot; never assume flat or read balance."""
        try:
            snapshot = account_exposure_snapshot(
                self.portfolio, self.cache, [self.config.instrument_id], fallback_price=price,
            )
            c = self.config
            multiplier = float(self.instrument.multiplier)
            decision = capital_fraction_decision(
                initial_capital=c.initial_capital,
                leverage=c.leverage,
                order_fraction=c.order_fraction,
                max_total_exposure_fraction=c.max_total_exposure_fraction,
                max_equivalent_leverage=c.max_equivalent_leverage,
                current_equity=snapshot.current_equity,
                current_gross_exposure=snapshot.current_gross_exposure,
                reserved_open_order_exposure=snapshot.reserved_open_order_exposure,
                price=price,
                contract_multiplier=multiplier,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=float(quantity),
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    float(self.instrument.min_quantity)
                    if self.instrument.min_quantity is not None else None
                ),
                min_notional=(
                    float(self.instrument.min_notional)
                    if self.instrument.min_notional is not None else None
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
                "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                "maximum_notional": decision.maximum_notional,
                "quantity": float(quantity),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._tenkan.reset()
        self._kijun.reset()
        self._senkou_b.reset()
        self._rsi.reset()
        self._differences.clear()
        self._closes.clear()
        self._cloud.clear()
        self._pending_reversal = None
        self._exit_pending = False
