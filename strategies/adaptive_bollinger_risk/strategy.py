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
from algorover_backtest_core.v3_snapshot import sizing_snapshot
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection


class AdaptiveBollingerRiskConfig(ManagedStrategyConfig, frozen=True):
    """Configuration matching the executable FMZ inputs."""

    instrument_id: InstrumentId
    bar_type: BarType
    bb_length: PositiveInt = 14
    bb_stddev: PositiveFloat = 1.5
    use_ema: bool = True
    ema_length: PositiveInt = 80
    use_trailing_stop: bool = True
    use_sl: bool = True
    use_tp: bool = False
    sl_dollars: float = 300.0
    tp_dollars: float = 1000.0
    use_bars_till_close: bool = True
    bars_till_close: PositiveInt = 10
    warmup_days: PositiveInt = 7


class _PineEma:
    """EMA state with an SMA seed and Pine-compatible recursive updates."""

    def __init__(self, period: int) -> None:
        self.period = period
        self.alpha = 2.0 / (period + 1.0)
        self._seed: list[float] = []
        self.value: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, value: float) -> None:
        if self.value is None:
            self._seed.append(value)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
            return
        self.value = self.alpha * value + (1.0 - self.alpha) * self.value

    def reset(self) -> None:
        self._seed.clear()
        self.value = None


class AdaptiveBollingerRisk(Strategy):
    """Bollinger rejection strategy with EMA, price, stop, and age exits."""

    def __init__(self, config: AdaptiveBollingerRiskConfig) -> None:
        super().__init__(config)
        if config.order_fraction > 1.0:
            raise ValueError("order_fraction must be <= 1")
        self.instrument: Instrument | None = None
        self.bollinger = BollingerBands(config.bb_length, config.bb_stddev)
        self.ema = _PineEma(config.ema_length)
        self._previous_open: float | None = None
        self._previous_close: float | None = None
        self._previous_upper: float | None = None
        self._previous_lower: float | None = None
        self._previous_ema: float | None = None
        self._entry_price: float | None = None
        self._pending_entry_price: float | None = None
        self._pending_reversal_side: OrderSide | None = None
        self._pending_reversal_price: float | None = None
        self._trailing_stop: float | None = None
        self._bars_since_entry: int | None = None
        self._was_position_open = False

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
            self._update_indicators_and_history(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return

        entry_side = self._update_indicators_and_history(bar)
        if not self._indicators_ready():
            return
        if self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return
        if self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id):
            return

        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        is_open = is_long or is_short
        self._sync_position_state(is_open)

        if is_open:
            reason = self._risk_exit_reason(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            )
            if reason is not None:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            if (is_long and entry_side == OrderSide.SELL) or (is_short and entry_side == OrderSide.BUY):
                self._pending_reversal_side = entry_side
                self._pending_reversal_price = bar.close.as_double()
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
                return
            self._update_trailing_stop(
                is_long=is_long,
                high=bar.high.as_double(),
                low=bar.low.as_double(),
                close=bar.close.as_double(),
            )
            return

        if entry_side is not None:
            self._enter(entry_side, bar.close.as_double())

    def on_position_closed(self, event) -> None:
        """Submit a queued opposite entry after the existing position closes."""
        if self._pending_reversal_side is None or self._pending_reversal_price is None:
            return
        side = self._pending_reversal_side
        price = self._pending_reversal_price
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._was_position_open = False
        self._enter(side, price)

    def _update_indicators_and_history(self, bar: Bar) -> OrderSide | None:
        """Update indicators and return the current entry signal, if any."""
        current_open = bar.open.as_double()
        current_close = bar.close.as_double()
        self.bollinger.update_raw(current_close, current_close, current_close)
        self.ema.update(current_close)

        current_ema = self.ema.value
        entry_side = self._entry_side(
            previous_open=self._previous_open,
            previous_close=self._previous_close,
            previous_upper=self._previous_upper,
            previous_lower=self._previous_lower,
            previous_ema=self._previous_ema,
            current_open=current_open,
            current_close=current_close,
            current_ema=current_ema,
            use_ema=self.config.use_ema,
        )

        self._previous_open = current_open
        self._previous_close = current_close
        self._previous_upper = self.bollinger.upper if self.bollinger.initialized else None
        self._previous_lower = self.bollinger.lower if self.bollinger.initialized else None
        self._previous_ema = current_ema
        return entry_side

    @staticmethod
    def _entry_side(
        *,
        previous_open: float | None,
        previous_close: float | None,
        previous_upper: float | None,
        previous_lower: float | None,
        previous_ema: float | None,
        current_open: float,
        current_close: float,
        current_ema: float | None,
        use_ema: bool,
    ) -> OrderSide | None:
        """Return BUY, SELL, or None from the two-bar FMZ conditions."""
        values = (
            previous_open,
            previous_close,
            previous_upper,
            previous_lower,
        )
        if any(value is None for value in values):
            return None
        ema_ready = previous_ema is not None and current_ema is not None
        ema_rising = ema_ready and current_ema > previous_ema
        ema_falling = ema_ready and current_ema < previous_ema
        sell = (
            previous_close > previous_upper
            and previous_close > previous_open
            and current_close < current_open
            and (not use_ema or ema_falling)
        )
        if sell:
            return OrderSide.SELL
        buy = (
            previous_close < previous_lower
            and current_close > current_open
            and (not use_ema or ema_rising)
        )
        return OrderSide.BUY if buy else None

    def _sync_position_state(self, is_open: bool) -> None:
        if is_open and not self._was_position_open:
            self._entry_price = self._pending_entry_price
            self._bars_since_entry = 0
            self._trailing_stop = None
        elif is_open and self._bars_since_entry is not None:
            self._bars_since_entry += 1
        elif not is_open:
            self._entry_price = None
            self._bars_since_entry = None
            self._trailing_stop = None
        self._was_position_open = is_open

    def _risk_exit_reason(
        self,
        *,
        is_long: bool,
        high: float,
        low: float,
        close: float,
    ) -> str | None:
        """Return the first active exit reason in deterministic order."""
        if self.config.use_trailing_stop and self._trailing_stop is not None:
            if (is_long and low <= self._trailing_stop) or (not is_long and high >= self._trailing_stop):
                return "trailing_stop"
        if self._entry_price is not None:
            if self.config.use_sl:
                stop = self._entry_price - self.config.sl_dollars if is_long else self._entry_price + self.config.sl_dollars
                if (is_long and close <= stop) or (not is_long and close >= stop):
                    return "stop_loss"
            if self.config.use_tp:
                target = self._entry_price + self.config.tp_dollars if is_long else self._entry_price - self.config.tp_dollars
                if (is_long and close >= target) or (not is_long and close <= target):
                    return "take_profit"
        if (
            self.config.use_bars_till_close
            and self._bars_since_entry is not None
            and self._bars_since_entry >= self.config.bars_till_close
        ):
            return "bars_till_close"
        return None

    def _update_trailing_stop(
        self,
        *,
        is_long: bool,
        high: float,
        low: float,
        close: float,
    ) -> None:
        if not self.config.use_trailing_stop:
            return
        if is_long and close >= self.bollinger.middle:
            self._trailing_stop = low
        elif not is_long and close <= self.bollinger.middle:
            self._trailing_stop = high

    def _indicators_ready(self) -> bool:
        return self.bollinger.initialized and (not self.config.use_ema or self.ema.initialized)

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self._pending_entry_price = price
        self.submit_order(order)

    def _qty(self, price: float):
        current_equity, current_gross_exposure, reserved_open_order_exposure = sizing_snapshot(self, price)
        assert self.instrument is not None
        try:
            decision = capital_fraction_decision(
                initial_capital=float(self.config.initial_capital),
                leverage=float(self.config.leverage),
                order_fraction=float(self.config.order_fraction),
                max_total_exposure_fraction=float(self.config.max_total_exposure_fraction),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                current_equity=current_equity,
                current_gross_exposure=current_gross_exposure,
                reserved_open_order_exposure=reserved_open_order_exposure,
                max_equivalent_leverage=float(self.config.max_equivalent_leverage or self.config.leverage),
            )
            quantity = round_order_quantity(
                raw_quantity=decision.raw_quantity,
                rounder=lambda raw: self.instrument.make_qty(raw, round_down=True),
            )
            minimums = validate_order_minimums(
                quantity=quantity.as_double(),
                price=price,
                contract_multiplier=float(self.instrument.multiplier),
                min_quantity=(self.instrument.min_quantity.as_double() if self.instrument.min_quantity else None),
                min_notional=(self.instrument.min_notional.as_double() if self.instrument.min_notional else None),
            )
        except OrderSizingError as exc:
            emit_order_sizing_rejection(
                strategy_slug="adaptive-bollinger-risk",
                error=exc,
                instrument_id=str(self.config.instrument_id),
            )
            return None
        emit_order_sizing_approved(
            strategy_slug="adaptive-bollinger-risk",
            instrument_id=str(self.config.instrument_id),
            context={
                "initial_capital": decision.initial_capital,
                "leverage": decision.leverage,
                "order_fraction": decision.order_fraction,
                "target_notional": decision.target_notional,
                "quantity": quantity.as_double(),
                "actual_notional": minimums.actual_notional,
            },
        )
        return quantity

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.bollinger.reset()
        self.ema.reset()
        self._previous_open = None
        self._previous_close = None
        self._previous_upper = None
        self._previous_lower = None
        self._previous_ema = None
        self._entry_price = None
        self._pending_entry_price = None
        self._pending_reversal_side = None
        self._pending_reversal_price = None
        self._trailing_stop = None
        self._bars_since_entry = None
        self._was_position_open = False
