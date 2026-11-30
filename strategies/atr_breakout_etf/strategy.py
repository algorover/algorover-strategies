from __future__ import annotations

from collections import deque
from datetime import timedelta
from typing import NamedTuple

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


class _Signals(NamedTuple):
    long_entry: bool
    short_entry: bool
    close_long: bool
    close_short: bool
    atr: float


class AtrBreakoutEtfConfig(ManagedStrategyConfig, frozen=True):
    instrument_id: InstrumentId
    bar_type: BarType
    breakout_lookback: PositiveInt = 20
    atr_period: PositiveInt = 14
    stop_loss_atr_multiplier: PositiveFloat = 2.0
    take_profit_atr_multiplier: PositiveFloat = 1.0
    trailing_stop_atr_multiplier: PositiveFloat = 3.5
    trailing_lookback: PositiveInt = 4
    max_sequel_trades: PositiveFloat = 1.0
    trade_long: bool = True
    trade_short: bool = False
    warmup_days: PositiveInt = 1


class AtrBreakoutEtf(Strategy):
    """Trade confirmed high or low breakouts with ATR-based exits.

    FMZ strategy 436650 uses one-minute bars. Entry signals use a crossing of the
    current high or low against the prior rolling extreme. Each accepted entry
    receives a fixed ATR stop. The source calculates a take-profit distance but
    never attaches it to an exit, so this port retains the parameter without
    inventing a take-profit order. A close-based ATR trail provides the other exit.
    """

    def __init__(self, config: AtrBreakoutEtfConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._atr = AverageTrueRange(
            int(config.atr_period),
            ma_type=MovingAverageType.WILDER,
        )
        self._highs: deque[float] = deque(maxlen=int(config.breakout_lookback))
        self._lows: deque[float] = deque(maxlen=int(config.breakout_lookback))
        self._closes: deque[float] = deque(maxlen=int(config.trailing_lookback))
        self._prev_high: float | None = None
        self._prev_low: float | None = None
        self._prev_high_reference: float | None = None
        self._prev_low_reference: float | None = None
        self._last_trailing_long: float | None = None
        self._prior_trailing_long: float | None = None
        self._last_trailing_short: float | None = None
        self._prior_trailing_short: float | None = None
        self._open_long_count = 0
        self._open_short_count = 0
        self._fixed_stop_price = 0.0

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
            self._advance(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)

        if self._fixed_stop_hit(high=high, low=low, is_long=is_long, is_short=is_short):
            self._close_all()
            is_long = False
            is_short = False

        signals = self._advance(bar)
        if self._has_pending():
            return

        entered_long = False
        entered_short = False
        if signals.long_entry and self.config.trade_long and not is_long:
            if is_short:
                self._close_all()
            self._set_fixed_stop(entry=close, atr=signals.atr, is_long=True)
            self._enter(OrderSide.BUY, close)
            entered_long = True
        elif signals.short_entry and self.config.trade_short and not is_short:
            if is_long:
                self._close_all()
            self._set_fixed_stop(entry=close, atr=signals.atr, is_long=False)
            self._enter(OrderSide.SELL, close)
            entered_short = True

        if signals.close_long and (is_long or entered_long):
            self._close_all()
        elif signals.close_short and (is_short or entered_short):
            self._close_all()

    def _advance(self, bar: Bar) -> _Signals:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        high_reference = max(self._highs) if self._highs else None
        low_reference = min(self._lows) if self._lows else None

        long_condition = bool(
            len(self._highs) == int(self.config.breakout_lookback)
            and high_reference is not None
            and self._prev_high is not None
            and self._prev_high_reference is not None
            and high > high_reference
            and self._prev_high <= self._prev_high_reference
        )
        short_condition = bool(
            len(self._lows) == int(self.config.breakout_lookback)
            and low_reference is not None
            and self._prev_low is not None
            and self._prev_low_reference is not None
            and low < low_reference
            and self._prev_low >= self._prev_low_reference
        )

        if long_condition:
            self._open_long_count += 1
            self._open_short_count = 0
        if short_condition:
            self._open_short_count += 1
            self._open_long_count = 0

        self._atr.update_raw(high, low, close)
        atr = float(self._atr.value) if self._atr.initialized else 0.0
        self._closes.append(close)
        current_trailing_long = None
        current_trailing_short = None
        if self._atr.initialized and len(self._closes) == int(self.config.trailing_lookback):
            distance = atr * float(self.config.trailing_stop_atr_multiplier)
            current_trailing_long = max(self._closes) - distance
            current_trailing_short = min(self._closes) + distance

        close_long = bool(
            self._last_trailing_long is not None
            and self._prior_trailing_long is not None
            and self._prev_low is not None
            and low < self._last_trailing_long
            and self._prev_low >= self._prior_trailing_long
        )
        close_short = bool(
            self._last_trailing_short is not None
            and self._prior_trailing_short is not None
            and self._prev_high is not None
            and high > self._last_trailing_short
            and self._prev_high <= self._prior_trailing_short
        )

        self._highs.append(high)
        self._lows.append(low)
        self._prev_high = high
        self._prev_low = low
        self._prev_high_reference = high_reference
        self._prev_low_reference = low_reference
        self._prior_trailing_long = self._last_trailing_long
        self._last_trailing_long = current_trailing_long
        self._prior_trailing_short = self._last_trailing_short
        self._last_trailing_short = current_trailing_short

        long_entry = bool(
            long_condition
            and self._atr.initialized
            and self._open_long_count <= float(self.config.max_sequel_trades)
        )
        short_entry = bool(
            short_condition
            and self._atr.initialized
            and self._open_short_count <= float(self.config.max_sequel_trades)
        )
        return _Signals(long_entry, short_entry, close_long, close_short, atr)

    def _set_fixed_stop(self, *, entry: float, atr: float, is_long: bool) -> None:
        distance = atr * float(self.config.stop_loss_atr_multiplier)
        self._fixed_stop_price = entry - distance if is_long else entry + distance

    def _fixed_stop_hit(
        self,
        *,
        high: float,
        low: float,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        if self._fixed_stop_price <= 0.0:
            return False
        if is_long:
            return low <= self._fixed_stop_price
        if is_short:
            return high >= self._fixed_stop_price
        return False

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._quantity(price)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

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
                strategy_slug="atr-breakout-etf", error=exc, instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="atr-breakout-etf",
            instrument_id=str(self.config.instrument_id),
            context={
                "target_notional": decision.target_notional,
                "actual_notional": minimums.actual_notional,
                "quantity": quantity.as_double(),
            },
        )
        return quantity

    def _close_all(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self._fixed_stop_price = 0.0

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._atr.reset()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._prev_high = None
        self._prev_low = None
        self._prev_high_reference = None
        self._prev_low_reference = None
        self._last_trailing_long = None
        self._prior_trailing_long = None
        self._last_trailing_short = None
        self._prior_trailing_short = None
        self._open_long_count = 0
        self._open_short_count = 0
        self._fixed_stop_price = 0.0
