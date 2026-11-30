from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy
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
from algorover_backtest_core.v3_snapshot import sizing_snapshot


def volume_confirmation(volume: float, average: float, change: float, multiplier: float) -> int:
    if average <= 0.0 or volume < average * multiplier:
        return 0
    return 1 if change > 0.0 else -1 if change < 0.0 else 0


def bracket_hit(
    *,
    long: bool,
    high: float,
    low: float,
    stop: float,
    take_profit: float,
    trailing: float,
) -> bool:
    if long:
        return (stop > 0.0 and low <= stop) or (take_profit > 0.0 and high >= take_profit) or (
            trailing > 0.0 and low <= trailing
        )
    return (stop > 0.0 and high >= stop) or (take_profit > 0.0 and low <= take_profit) or (
        trailing > 0.0 and high >= trailing
    )


class BtcEmaTrendQuantelseConfig(ManagedStrategyConfig, frozen=True):
    """QuantElse BTC EMA parent strategy translated to native NautilusTrader."""

    instrument_id: InstrumentId
    bar_type: BarType
    confirmation_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    fast_period: PositiveInt = 24
    slow_period: PositiveInt = 50
    volume_period: PositiveInt = 20
    volume_multiplier: PositiveFloat = 1.1
    atr_period: PositiveInt = 14
    max_atr_pct: PositiveFloat = 0.06
    stop_loss_pct: PositiveFloat = 2.0
    take_profit_pct: PositiveFloat = 4.0
    trailing_stop_pct: PositiveFloat = 1.5
    cooldown_bars: PositiveInt = 4
    warmup_days: PositiveInt = 120


class BtcEmaTrendQuantelse(Strategy):
    """4H EMA alpha gated by 1H volume direction and an ATR volatility veto."""

    def __init__(self, config: BtcEmaTrendQuantelseConfig) -> None:
        super().__init__(config)
        if config.fast_period >= config.slow_period:
            raise ValueError("fast_period must be less than slow_period")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.confirmation_bar_type = BarType.from_str(
            f"{config.instrument_id}-{config.confirmation_bar_spec}",
        )
        self._fast = ExponentialMovingAverage(int(config.fast_period))
        self._slow = ExponentialMovingAverage(int(config.slow_period))
        self._volume_sma = SimpleMovingAverage(int(config.volume_period))
        self._atr = AverageTrueRange(int(config.atr_period))
        self._previous_confirmation_close: float | None = None
        self._confirmation = 0
        self._vetoed = True
        self._peak = 0.0
        self._trough = 0.0
        self._stop_price = 0.0
        self._take_profit = 0.0
        self._cooldown_remaining = 0

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        for bar_type in {self.signal_bar_type, self.confirmation_bar_type}:
            self.request_bars(bar_type, start=start)
            self.subscribe_bars(bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.confirmation_bar_type:
            self._update_confirmation(data)
        if data.bar_type == self.signal_bar_type:
            self._update_alpha(data.close.as_double())

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.confirmation_bar_type:
            self._update_confirmation(bar)
        if bar.bar_type != self.signal_bar_type:
            return

        high, low, close = bar.high.as_double(), bar.low.as_double(), bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if is_long or is_short:
            self._update_trailing(long=is_long, high=high, low=low)
            if bracket_hit(
                long=is_long,
                high=high,
                low=low,
                stop=self._stop_price,
                take_profit=self._take_profit,
                trailing=self._trailing_price(long=is_long),
            ):
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk()
                self._cooldown_remaining = int(self.config.cooldown_bars)
                is_long = is_short = False

        direction = self._update_alpha(close)
        if self._has_pending():
            return
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1
            return
        signal = direction if direction != 0 and direction == self._confirmation and not self._vetoed else 0
        if signal == 0:
            if is_long or is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                self._clear_risk()
            return
        if signal > 0 and not is_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.BUY, close)
            self._arm_risk(long=True, price=close)
        elif signal < 0 and not is_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self._enter(OrderSide.SELL, close)
            self._arm_risk(long=False, price=close)

    def _update_alpha(self, close: float) -> int:
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            return 0
        fast, slow = float(self._fast.value), float(self._slow.value)
        return 1 if fast > slow and close > fast else -1 if fast < slow and close < fast else 0

    def _update_confirmation(self, bar: Bar) -> None:
        close = bar.close.as_double()
        previous = self._previous_confirmation_close
        average = float(self._volume_sma.value) if self._volume_sma.initialized else 0.0
        self._volume_sma.update_raw(bar.volume.as_double())
        self._atr.handle_bar(bar)
        if previous is not None:
            self._confirmation = volume_confirmation(
                bar.volume.as_double(), average, close - previous, float(self.config.volume_multiplier),
            )
        self._previous_confirmation_close = close
        self._vetoed = not self._atr.initialized or float(self._atr.value) / max(close, 1e-12) >= float(
            self.config.max_atr_pct
        )

    def _arm_risk(self, *, long: bool, price: float) -> None:
        stop = float(self.config.stop_loss_pct) / 100.0
        take = float(self.config.take_profit_pct) / 100.0
        self._peak = self._trough = price
        self._stop_price = price * (1.0 - stop if long else 1.0 + stop)
        self._take_profit = price * (1.0 + take if long else 1.0 - take)

    def _update_trailing(self, *, long: bool, high: float, low: float) -> None:
        if long:
            self._peak = max(self._peak, high)
        else:
            self._trough = min(self._trough or low, low)

    def _trailing_price(self, *, long: bool) -> float:
        ratio = float(self.config.trailing_stop_pct) / 100.0
        return self._peak * (1.0 - ratio) if long else self._trough * (1.0 + ratio)

    def _clear_risk(self) -> None:
        self._peak = self._trough = self._stop_price = self._take_profit = 0.0

    def _has_pending(self) -> bool:
        return bool(self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id) or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id))

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(self.order_factory.market(instrument_id=self.config.instrument_id, order_side=side, quantity=quantity))

    def _qty(self, price: float):
        assert self.instrument is not None
        multiplier = float(self.instrument.multiplier)
        try:
            equity, gross, reserved = sizing_snapshot(self, price)
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(
                    self.config.max_equivalent_leverage or self.config.leverage
                ),
                price=price,
                contract_multiplier=multiplier,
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
                price=price,
                contract_multiplier=multiplier,
                min_quantity=(
                    self.instrument.min_quantity.as_double()
                    if self.instrument.min_quantity else None
                ),
                min_notional=(
                    self.instrument.min_notional.as_double()
                    if self.instrument.min_notional else None
                ),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="btc-ema-trend-quantelse",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="btc-ema-trend-quantelse",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        for bar_type in {self.signal_bar_type, self.confirmation_bar_type}:
            self.unsubscribe_bars(bar_type)

    def on_reset(self) -> None:
        self._fast.reset(); self._slow.reset(); self._volume_sma.reset(); self._atr.reset()
        self._previous_confirmation_close = None
        self._confirmation = 0; self._vetoed = True; self._cooldown_remaining = 0
        self._clear_risk()
