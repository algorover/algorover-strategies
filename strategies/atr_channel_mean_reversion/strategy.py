from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange, MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError, capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity, validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from algorover_backtest_core.v3_snapshot import sizing_snapshot


class _PineEma:
    """Calculate Pine EMA values with the first source value as the seed."""

    def __init__(self, period: int) -> None:
        self.alpha = 2.0 / (period + 1.0)
        self.value: float | None = None

    def update(self, source: float) -> float:
        if self.value is None:
            self.value = source
        else:
            self.value = self.alpha * source + (1.0 - self.alpha) * self.value
        return self.value

    def reset(self) -> None:
        self.value = None


def _evaluate_bar_signal(
    *,
    open_price: float,
    high: float,
    low: float,
    close: float,
    previous_low: float | None,
    atr: float,
    ema: float,
    stop_loss_multiplier: float,
    buy_price: float | None,
    is_long: bool,
) -> tuple[bool, bool, bool]:
    """Return entry, exit, and stop flags using the source expression order."""
    enter_long = not is_long and low < open_price - atr
    mean_exit = (
        is_long
        and previous_low is not None
        and high > ema
        and close < previous_low
    )
    upper_channel_exit = high > open_price + atr
    stop_exit = (
        is_long
        and buy_price is not None
        and low < buy_price - stop_loss_multiplier * atr
    )
    return enter_long, mean_exit or upper_channel_exit or stop_exit, stop_exit


class AtrChannelMeanReversionConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 10
    stop_loss_multiplier: PositiveFloat = 1.5
    warmup_days: PositiveInt = 45


class AtrChannelMeanReversion(Strategy):
    """Trade the long-only ATR channel mean-reversion rules on daily bars."""

    def __init__(self, config: AtrChannelMeanReversionConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.atr = AverageTrueRange(config.atr_period, ma_type=MovingAverageType.WILDER)
        self.ema = _PineEma(config.atr_period)
        self.previous_low: float | None = None
        self.buy_price: float | None = None
        self._entry_signal_previous = False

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
            self._update_indicators(data)
            self.previous_low = data.low.as_double()

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self._update_indicators(bar)

        # A Pine market entry signaled on the prior close fills at this bar's open.
        if self._entry_signal_previous:
            self.buy_price = open_price
            self._entry_signal_previous = False

        if not self.atr.initialized or self.ema.value is None:
            self.previous_low = low
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        enter_long, exit_long, _ = _evaluate_bar_signal(
            open_price=open_price,
            high=high,
            low=low,
            close=close,
            previous_low=self.previous_low,
            atr=self.atr.value,
            ema=self.ema.value,
            stop_loss_multiplier=self.config.stop_loss_multiplier,
            buy_price=self.buy_price,
            is_long=is_long,
        )
        self.previous_low = low

        if self._has_pending():
            return
        if is_long and exit_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.buy_price = None
        elif enter_long:
            self._enter_long(close)

    def _update_indicators(self, bar: Bar) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        self.atr.update_raw(high, low, close)
        self.ema.update(close)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter_long(self, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=OrderSide.BUY,
                quantity=quantity,
            ),
        )
        self._entry_signal_previous = True

    def _quantity(self, price: float):
        assert self.instrument is not None
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital), leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
                price=price, contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity, current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(), price=price, contract_multiplier=float(self.instrument.multiplier),
                min_quantity=self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None,
                min_notional=self.instrument.min_notional.as_double() if self.instrument.min_notional else None,
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="atr-channel-mean-reversion", error=exc, instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-channel-mean-reversion",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.atr.reset()
        self.ema.reset()
        self.previous_low = None
        self.buy_price = None
        self._entry_signal_previous = False
