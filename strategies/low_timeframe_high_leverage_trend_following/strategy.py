from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import timedelta

from algorover_backtest_core.contingent_orders import contingent_orders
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
from nautilus_trader.model.orders import Order
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "low-timeframe-high-leverage-trend-following"


@dataclass(frozen=True)
class TradeSignal:
    """Describe a completed-bar entry and its source-price protective levels."""

    direction: str
    stop_loss: float
    take_profit: float


class ExponentialMovingAverage:
    """Track Pine's recursive EMA from the first available close."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float) -> float:
        """Return the EMA after consuming one completed-bar close."""
        self.value = value if self.value is None else self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class WilderRsi:
    """Calculate RSI with Pine-compatible Wilder smoothing."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RSI length must be positive")
        self.length = length
        self.previous_close: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, close: float) -> float | None:
        """Return RSI once enough close-to-close changes are available."""
        if self.previous_close is None:
            self.previous_close = close
            return None
        change = close - self.previous_close
        self.previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.length:
                return None
            self.average_gain = sum(self.gains) / self.length
            self.average_loss = sum(self.losses) / self.length
        else:
            self.average_gain = (self.average_gain * (self.length - 1) + gain) / self.length
            self.average_loss = (self.average_loss * (self.length - 1) + loss) / self.length
        if self.average_loss == 0.0:
            return 50.0 if self.average_gain == 0.0 else 100.0
        relative_strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)


class TrendSignalModel:
    """Combine the source EMA cross, RSI, and volume spike conditions."""

    def __init__(
        self,
        *,
        ema_length: int,
        rsi_length: int,
        rsi_threshold: float,
        volume_sma_length: int,
        volume_multiplier: float,
        stop_loss_percent: float,
        risk_reward_ratio: float,
    ) -> None:
        self.ema = ExponentialMovingAverage(ema_length)
        self.rsi = WilderRsi(rsi_length)
        self.rsi_threshold = rsi_threshold
        self.volumes: deque[float] = deque(maxlen=volume_sma_length)
        self.volume_sma_length = volume_sma_length
        self.volume_multiplier = volume_multiplier
        self.stop_loss_fraction = stop_loss_percent / 100.0
        self.risk_reward_ratio = risk_reward_ratio
        self.previous_close: float | None = None
        self.previous_ema: float | None = None

    def update(self, close: float, volume: float) -> TradeSignal | None:
        """Return LONG or SHORT with fixed protective prices, otherwise None."""
        current_ema = self.ema.update(close)
        current_rsi = self.rsi.update(close)
        self.volumes.append(volume)
        average_volume = (
            sum(self.volumes) / self.volume_sma_length
            if len(self.volumes) == self.volume_sma_length
            else None
        )
        crossed_up = (
            self.previous_close is not None
            and self.previous_ema is not None
            and self.previous_close <= self.previous_ema
            and close > current_ema
        )
        crossed_down = (
            self.previous_close is not None
            and self.previous_ema is not None
            and self.previous_close >= self.previous_ema
            and close < current_ema
        )
        self.previous_close = close
        self.previous_ema = current_ema
        if current_rsi is None or average_volume is None or volume <= average_volume * self.volume_multiplier:
            return None
        if crossed_up and current_rsi > self.rsi_threshold:
            stop = close * (1.0 - self.stop_loss_fraction)
            return TradeSignal("LONG", stop, close + (close - stop) * self.risk_reward_ratio)
        if crossed_down and current_rsi < 100.0 - self.rsi_threshold:
            stop = close * (1.0 + self.stop_loss_fraction)
            return TradeSignal("SHORT", stop, close - (stop - close) * self.risk_reward_ratio)
        return None


class LowTimeframeHighLeverageTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 482513 hourly trend-following configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    ema_length: PositiveInt = 9
    rsi_length: PositiveInt = 14
    rsi_threshold: PositiveFloat = 50.0
    volume_sma_length: PositiveInt = 50
    volume_multiplier: PositiveFloat = 1.5
    stop_loss_percent: PositiveFloat = 1.3
    risk_reward_ratio: PositiveFloat = 2.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 40.0
    order_fraction: PositiveFloat = 0.01598115
    max_equivalent_leverage: PositiveFloat = 40.0
    max_total_exposure_fraction: PositiveFloat = 0.0192
    manage_contingent_orders: bool = True  # Binance has no OCO/OTO order lists: the strategy manages linked orders


class LowTimeframeHighLeverageTrendFollowing(Strategy):
    """Trade hourly EMA crosses confirmed by RSI and elevated volume.

    Managed runtime contract: every bracket entry is sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. The venue
    stop-market and take-profit legs of the bracket stay resting reduce-only orders
    and are refreshed on a repeated same-side signal as in the source. An opposite
    signal cancels the bracket, closes the position reduce-only and submits the new
    bracket only from ``on_position_closed`` once the account is flat with no pending
    orders. After a restart, an open position without any strategy order gets its
    reduce-only stop and target rebuilt from the actual average entry price.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (legacy fixed 1 BTC
    mapped to order_fraction at venue leverage 40), close-then-open reversal and
    restart protection rebuild.
    """

    def __init__(self, config: LowTimeframeHighLeverageTrendFollowingConfig) -> None:
        super().__init__(config)
        if not 0.0 < config.rsi_threshold < 100.0:
            raise ValueError("RSI threshold must be between zero and one hundred")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_percent < 100.0:
            raise ValueError("stop_loss_percent must be in [0.1, 100)")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type != requested:
            raise ValueError("Input bar type must match signal_bar_spec")
        self.signal_bar_type = requested
        self.instrument: Instrument | None = None
        self.model = self._new_model()
        self.stop_order: Order | None = None
        self.take_profit_order: Order | None = None
        self._deferred_signal: tuple[TradeSignal, float] | None = None

    def _new_model(self) -> TrendSignalModel:
        """Return fresh indicator state for startup and engine resets."""
        return TrendSignalModel(
            ema_length=self.config.ema_length,
            rsi_length=self.config.rsi_length,
            rsi_threshold=float(self.config.rsi_threshold),
            volume_sma_length=self.config.volume_sma_length,
            volume_multiplier=float(self.config.volume_multiplier),
            stop_loss_percent=float(self.config.stop_loss_percent),
            risk_reward_ratio=float(self.config.risk_reward_ratio),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.signal_bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type == self.signal_bar_type:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal = self.model.update(bar.close.as_double(), bar.volume.as_double())
        if not allow_orders or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_signal = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if (is_long or is_short) and not self._has_pending_orders():
            self._rebuild_protection(is_long=is_long)
            return
        if signal is None or self._has_inflight_orders():
            return
        same_side = (signal.direction == "LONG" and is_long) or (signal.direction == "SHORT" and is_short)
        if same_side:
            self._refresh_protection(signal)
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_signal = (signal, bar.close.as_double())
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending_orders():
            return
        self._submit_bracket(signal, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        deferred = self._deferred_signal
        self._deferred_signal = None
        if not self._is_flat():
            return
        if self._has_pending_orders():
            # Leftover reduce-only protection (e.g. rebuilt after a restart) is cancelled.
            self.cancel_all_orders(self.config.instrument_id)
            return
        self.stop_order = None
        self.take_profit_order = None
        if deferred is not None:
            self._submit_bracket(*deferred)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_inflight_orders(self) -> bool:
        """Return whether strategy-owned orders are awaiting an exchange response."""
        return bool(
            self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_protection(self, *, is_long: bool) -> None:
        """Restart safety: restore the reduce-only stop and target from the actual fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        entry = float(positions[0].avg_px_open) if positions else 0.0
        size = float(positions[0].quantity) if positions else 0.0
        if entry <= 0.0 or size <= 0.0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        fraction = self.model.stop_loss_fraction
        rr = self.model.risk_reward_ratio
        if is_long:
            stop = entry * (1.0 - fraction)
            target = entry + (entry - stop) * rr
            exit_side = OrderSide.SELL
        else:
            stop = entry * (1.0 + fraction)
            target = entry - (stop - entry) * rr
            exit_side = OrderSide.BUY
        quantity = self.instrument.make_qty(size)
        self.stop_order = self.order_factory.stop_market(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            trigger_price=self.instrument.make_price(stop),
            reduce_only=True,
        )
        self.take_profit_order = self.order_factory.limit(
            instrument_id=self.config.instrument_id,
            order_side=exit_side,
            quantity=quantity,
            price=self.instrument.make_price(target),
            reduce_only=True,
            post_only=False,
        )
        self.submit_order(self.stop_order)
        self.submit_order(self.take_profit_order)

    def _submit_bracket(self, signal: TradeSignal, price: float) -> None:
        assert self.instrument is not None
        quantity = self._qty(price)
        if quantity is None:
            return
        try:
            stop_price = self.instrument.make_price(signal.stop_loss)
            target_price = self.instrument.make_price(signal.take_profit)
        except ValueError as exc:
            self.log.warning(f"Unable to create entry bracket: {exc}")
            return
        order_list = contingent_orders(self).submit_bracket(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if signal.direction == "LONG" else OrderSide.SELL,
            quantity=quantity,
            tp_price=target_price,
            tp_post_only=False,
            sl_trigger_price=stop_price,
        )
        self.stop_order = order_list.orders[1]
        self.take_profit_order = order_list.orders[2]

    def _refresh_protection(self, signal: TradeSignal) -> None:
        """Match Pine's repeated strategy.exit update for an existing entry ID."""
        assert self.instrument is not None
        stop_price = self.instrument.make_price(signal.stop_loss)
        target_price = self.instrument.make_price(signal.take_profit)
        if self.stop_order is not None and self.stop_order.is_open:
            self.modify_order(self.stop_order, trigger_price=stop_price)
        if self.take_profit_order is not None and self.take_profit_order.is_open:
            self.modify_order(self.take_profit_order, price=target_price)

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
        self._deferred_signal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.model = self._new_model()
        self.stop_order = None
        self.take_profit_order = None
        self._deferred_signal = None
