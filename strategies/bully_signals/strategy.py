from __future__ import annotations
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.order_sizing import validate_order_minimums

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.config import StrategyConfig
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


class SourceQqe:
    """Reproduce the Pine RSI, EMA, QQE bands, and one-bar cross signals."""

    def __init__(self, rsi_period: int, smoothing: int, qqe_factor: float) -> None:
        if rsi_period <= 0 or smoothing <= 0 or qqe_factor <= 0.0:
            raise ValueError("QQE parameters must be positive")
        self.rsi_period = rsi_period
        self.smoothing = smoothing
        self.qqe_factor = qqe_factor
        self.wilders_period = rsi_period * 2 - 1
        self.reset()

    def reset(self) -> None:
        self._previous_close: float | None = None
        self._gain_seed: list[float] = []
        self._loss_seed: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi_ema: float | None = None
        self._atr_ema: float | None = None
        self._dar_ema: float | None = None
        self._previous_rsi_ema: float | None = None
        self._long_band: float | None = None
        self._short_band: float | None = None
        self._previous_long_band: float | None = None
        self._previous_short_band: float | None = None
        self._trend = 1
        self._long_count = 0
        self._short_count = 0
        self.initialized = False

    @staticmethod
    def _ema(previous: float | None, value: float, period: int) -> float:
        if previous is None:
            return value
        alpha = 2.0 / (period + 1.0)
        return alpha * value + (1.0 - alpha) * previous

    @staticmethod
    def _cross(
        current_left: float,
        previous_left: float | None,
        current_right: float,
        previous_right: float | None,
    ) -> bool:
        if previous_left is None or previous_right is None:
            return False
        return (
            current_left > current_right and previous_left <= previous_right
        ) or (
            current_left < current_right and previous_left >= previous_right
        )

    def _update_rsi(self, close: float) -> float | None:
        if self._previous_close is None:
            self._previous_close = close
            return None
        change = close - self._previous_close
        self._previous_close = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self._average_gain is None or self._average_loss is None:
            self._gain_seed.append(gain)
            self._loss_seed.append(loss)
            if len(self._gain_seed) < self.rsi_period:
                return None
            self._average_gain = sum(self._gain_seed) / self.rsi_period
            self._average_loss = sum(self._loss_seed) / self.rsi_period
        else:
            self._average_gain = (
                self._average_gain * (self.rsi_period - 1) + gain
            ) / self.rsi_period
            self._average_loss = (
                self._average_loss * (self.rsi_period - 1) + loss
            ) / self.rsi_period
        if self._average_loss == 0.0:
            return 100.0 if self._average_gain > 0.0 else 50.0
        if self._average_gain == 0.0:
            return 0.0
        return 100.0 - 100.0 / (1.0 + self._average_gain / self._average_loss)

    def update(self, close: float) -> int:
        """Return ``1`` for a long signal, ``-1`` for short, or ``0``."""
        rsi = self._update_rsi(close)
        if rsi is None:
            return 0
        rsi_ema = self._ema(self._rsi_ema, rsi, self.smoothing)
        self._rsi_ema = rsi_ema
        if self._previous_rsi_ema is None:
            self._previous_rsi_ema = rsi_ema
            return 0
        atr_rsi = abs(rsi_ema - self._previous_rsi_ema)
        self._atr_ema = self._ema(self._atr_ema, atr_rsi, self.wilders_period)
        self._dar_ema = self._ema(self._dar_ema, self._atr_ema, self.wilders_period)
        dar = self._dar_ema * self.qqe_factor
        new_long = rsi_ema - dar
        new_short = rsi_ema + dar
        prior_long = self._long_band
        prior_short = self._short_band
        long_band = new_long
        short_band = new_short
        if prior_long is not None and self._previous_rsi_ema > prior_long and rsi_ema > prior_long:
            long_band = max(prior_long, new_long)
        if prior_short is not None and self._previous_rsi_ema < prior_short and rsi_ema < prior_short:
            short_band = min(prior_short, new_short)

        cross_short = self._cross(
            rsi_ema,
            self._previous_rsi_ema,
            prior_short if prior_short is not None else short_band,
            self._previous_short_band,
        )
        cross_long = self._cross(
            prior_long if prior_long is not None else long_band,
            self._previous_long_band,
            rsi_ema,
            self._previous_rsi_ema,
        )
        if cross_short:
            self._trend = 1
        elif cross_long:
            self._trend = -1
        trail = long_band if self._trend == 1 else short_band
        self._long_count = self._long_count + 1 if trail < rsi_ema else 0
        self._short_count = self._short_count + 1 if trail > rsi_ema else 0
        signal = 1 if self._long_count == 1 else -1 if self._short_count == 1 else 0

        self._previous_long_band = prior_long
        self._previous_short_band = prior_short
        self._long_band = long_band
        self._short_band = short_band
        self._previous_rsi_ema = rsi_ema
        self.initialized = True
        return signal


class BullySignalsStrategyConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration preserving the numeric defaults from FMZ 376314."""

    instrument_id: InstrumentId
    bar_type: BarType
    initial_capital: float = 100000.0
    leverage: float = 1.0
    order_fraction: float = 0.3
    max_equivalent_leverage: float = 10.0
    max_total_exposure_fraction: float = 1.0
    rsi_period: PositiveInt = 14
    rsi_smoothing: PositiveInt = 6
    qqe_factor: PositiveFloat = 4.238
    threshold: PositiveFloat = 10.0
    quantity: PositiveFloat = 1.0
    warmup_days: PositiveInt = 4
    trade_start_ns: PositiveInt = 1


class BullySignalsStrategy(Strategy):
    """Bidirectional one-hour QQE strategy preserving source reversals."""

    def __init__(self, config: BullySignalsStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.qqe = SourceQqe(
            config.rsi_period,
            config.rsi_smoothing,
            float(config.qqe_factor),
        )

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument not found: {self.config.instrument_id}")
            self.stop()
            return
        self.request_bars(
            self.config.bar_type,
            start=self.clock.utc_now() - timedelta(days=self.config.warmup_days),
        )
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            self._process_bar(data, allow_orders=False)

    def on_bar(self, bar: Bar) -> None:
        self._last_price = bar.close.as_double()
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        self._process_bar(bar, allow_orders=bar.ts_event >= self.config.trade_start_ns)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        signal = self.qqe.update(bar.close.as_double())
        if not allow_orders or signal == 0:
            return
        side = OrderSide.BUY if signal > 0 else OrderSide.SELL
        if self._already_on_side(side):
            return
        self.cancel_all_orders(self.config.instrument_id)
        self._submit_entry(side, self._reversal_quantity(side))

    def _already_on_side(self, side: OrderSide) -> bool:
        if side == OrderSide.BUY:
            return self.portfolio.is_net_long(self.config.instrument_id)
        return self.portfolio.is_net_short(self.config.instrument_id)

    def _reversal_quantity(self, side: OrderSide) -> float:
        """Return base size plus opposite exposure for an atomic reversal."""
        opposite = (
            self.portfolio.is_net_short(self.config.instrument_id)
            if side == OrderSide.BUY
            else self.portfolio.is_net_long(self.config.instrument_id)
        )
        if not opposite:
            return float(self.config.quantity)
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        open_quantity = sum(position.quantity.as_double() for position in positions)
        return open_quantity + float(self.config.quantity)

    def _submit_entry(self, side: OrderSide, raw_quantity: float) -> None:
        """Submit a source-style entry or atomic opposite-side reversal."""
        assert self.instrument is not None
        quantity = self._managed_quantity(self._last_price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _managed_quantity(self, price: float):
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
                strategy_slug="bully-signals", instrument_id=str(self.config.instrument_id),
                error=error,
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="bully-signals", instrument_id=str(self.config.instrument_id),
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
        self.qqe.reset()

        return True
