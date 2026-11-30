from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.indicators import BollingerBands
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class BollingerBandsRsiObvStrategyConfig(ManagedStrategyConfig, frozen=True):
    """Configure the hourly Bollinger Bands, RSI, and OBV strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    length: PositiveInt = 20
    multiplier: PositiveFloat = 2.0
    trade_size: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 8.0
    max_hold_bars: PositiveInt = 168
    warmup_days: PositiveInt = 2


class BollingerBandsRsiObvStrategy(Strategy):
    """Trade the source's close-based Bollinger, RSI, and OBV conditions."""

    RSI_LENGTH = 14

    def __init__(self, config: BollingerBandsRsiObvStrategyConfig) -> None:
        super().__init__(config)
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.length, config.multiplier)
        self._previous_close: float | None = None
        self._obv = 0.0
        self._rsi_seed_gains: list[float] = []
        self._rsi_seed_losses: list[float] = []
        self._average_gain: float | None = None
        self._average_loss: float | None = None
        self._rsi: float | None = None
        self._obv_change = 0.0
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0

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

        self._update_indicators(bar)
        if not self.bollinger.initialized or self._rsi is None:
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        direction = self._current_direction()
        target = self._target_direction(
            current_direction=direction,
            close=bar.close.as_double(),
            basis=self.bollinger.middle,
            upper=self.bollinger.upper,
            lower=self.bollinger.lower,
            rsi=self._rsi,
            obv_change=self._obv_change,
        )
        if direction == 0 and self._pending_direction:
            target = self._pending_direction
        current_side = direction
        if current_side:
            self._bars_in_position += 1
            positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            if positions:
                entry = float(positions[0].avg_px_open)
                stop_pct = float(self.config.stop_loss_pct) / 100.0
                stopped = (current_side > 0 and bar.close.as_double() <= entry * (1.0 - stop_pct)) or (
                    current_side < 0 and bar.close.as_double() >= entry * (1.0 + stop_pct)
                )
                if stopped or self._bars_in_position >= int(self.config.max_hold_bars):
                    self.cancel_all_orders(self.config.instrument_id)
                    self.close_all_positions(self.config.instrument_id, reduce_only=True)
                    self._bars_in_position = 0
                    self._pending_direction = 0
                    return
        if target == direction:
            return
        if target == 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._bars_in_position = 0
            return
        if direction != 0:
            self.cancel_all_orders(self.config.instrument_id)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._pending_direction = target
            self._pending_size_multiplier = 2.0
            self._bars_in_position = 0
            return
        size_multiplier = self._pending_size_multiplier if self._pending_direction else 1.0
        if self._pending_direction:
            target = self._pending_direction
            self._pending_direction = 0
            self._pending_size_multiplier = 1.0
        side = OrderSide.BUY if target == 1 else OrderSide.SELL
        self._submit_market_order(side, bar.close.as_double(), size_multiplier)

    def _update_indicators(self, bar: Bar) -> None:
        """Update Bollinger Bands, Pine-style RSI, and cumulative OBV for one bar."""
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self.bollinger.update_raw(close, close, close)
        self._obv_change = 0.0

        if self._previous_close is not None:
            change = close - self._previous_close
            gain = max(change, 0.0)
            loss = max(-change, 0.0)
            self._update_rsi(gain, loss)
            if change > 0.0:
                self._obv_change = volume
            elif change < 0.0:
                self._obv_change = -volume
            self._obv += self._obv_change

        self._previous_close = close

    def _update_rsi(self, gain: float, loss: float) -> None:
        """Apply Pine's RMA initialization and recurrence to RSI gains and losses."""
        if self._average_gain is None or self._average_loss is None:
            self._rsi_seed_gains.append(gain)
            self._rsi_seed_losses.append(loss)
            if len(self._rsi_seed_gains) < self.RSI_LENGTH:
                return
            self._average_gain = sum(self._rsi_seed_gains) / self.RSI_LENGTH
            self._average_loss = sum(self._rsi_seed_losses) / self.RSI_LENGTH
        else:
            weight = self.RSI_LENGTH - 1
            self._average_gain = (self._average_gain * weight + gain) / self.RSI_LENGTH
            self._average_loss = (self._average_loss * weight + loss) / self.RSI_LENGTH

        self._rsi = self._rsi_value(self._average_gain, self._average_loss)

    @staticmethod
    def _rsi_value(average_gain: float, average_loss: float) -> float | None:
        """Return RSI in [0, 100], or None when both averages are zero."""
        if average_loss == 0.0:
            return 100.0 if average_gain > 0.0 else None
        if average_gain == 0.0:
            return 0.0
        relative_strength = average_gain / average_loss
        return 100.0 - 100.0 / (1.0 + relative_strength)

    def _current_direction(self) -> int:
        """Return the net position direction as -1, 0, or 1."""
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    @staticmethod
    def _target_direction(
        *,
        current_direction: int,
        close: float,
        basis: float,
        upper: float,
        lower: float,
        rsi: float,
        obv_change: float,
    ) -> int:
        """Return the direction after the source's mutually exclusive bar conditions."""
        if close > basis and rsi > 50.0 and obv_change > 0.0:
            return 1
        if close < basis and rsi < 50.0 and obv_change < 0.0:
            return -1
        if current_direction == 1 and close < lower:
            return 0
        if current_direction == -1 and close > upper:
            return 0
        return current_direction

    def _submit_market_order(self, side: OrderSide, close: float, size_multiplier: float) -> None:
        """Submit the immediately activated Pine stop entry at the next fill opportunity."""
        assert self.instrument is not None
        try:
            equity, gross, reserved = sizing_snapshot(self, close)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction) * float(self.config.trade_size) * size_multiplier,
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=equity,
                current_gross_exposure=gross,
                reserved_open_order_exposure=reserved,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=close,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(strategy_slug="bollinger-bands-rsi-obv", error=exc,
                instrument_id=str(self.config.instrument_id))
            return
        emit_order_sizing_approved(strategy_slug="bollinger-bands-rsi-obv",
            instrument_id=str(self.config.instrument_id), context={
                "current_equity":equity,"current_gross_exposure":gross,"reserved_open_order_exposure":reserved,
                "target_notional":decision.target_notional,"quantity":quantity.as_double(),
                "actual_notional":minimums.actual_notional})
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self._previous_close = None
        self._obv = 0.0
        self._rsi_seed_gains.clear()
        self._rsi_seed_losses.clear()
        self._average_gain = None
        self._average_loss = None
        self._rsi = None
        self._obv_change = 0.0
        self._bars_in_position = 0
        self._pending_direction = 0
        self._pending_size_multiplier = 1.0
