from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-rsi-swing-sniper"
PRICE_SOURCES = {"open", "high", "low", "close", "hl2", "hlc3", "hlcc4", "ohlc4"}


def select_price(*, name: str, open_price: float, high: float, low: float, close: float) -> float:
    """Return one of the selectable Pine price sources."""
    values = {
        "open": open_price,
        "high": high,
        "low": low,
        "close": close,
        "hl2": (high + low) / 2.0,
        "hlc3": (high + low + close) / 3.0,
        "hlcc4": (high + low + close * 2.0) / 4.0,
        "ohlc4": (open_price + high + low + close) / 4.0,
    }
    try:
        return values[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class PineEma:
    """Track an EMA with Pine's first-value seed and recursive updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("EMA length must be positive")
        self.length = length
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.value = value
        else:
            alpha = 2.0 / (self.length + 1.0)
            self.value = alpha * value + (1.0 - alpha) * self.value
        return self.value


class PineRsi:
    """Track the source RSI even though it only controls candle coloring."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RSI length must be positive")
        self.length = length
        self.previous: float | None = None
        self.gain_seed: list[float] = []
        self.loss_seed: list[float] = []
        self.average_gain: float | None = None
        self.average_loss: float | None = None

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        if self.average_gain is None or self.average_loss is None:
            self.gain_seed.append(gain)
            self.loss_seed.append(loss)
            if len(self.gain_seed) < self.length:
                return None
            self.average_gain = sum(self.gain_seed) / self.length
            self.average_loss = sum(self.loss_seed) / self.length
        else:
            self.average_gain = (self.average_gain * (self.length - 1) + gain) / self.length
            self.average_loss = (self.average_loss * (self.length - 1) + loss) / self.length
        if self.average_loss == 0.0:
            return 100.0 if self.average_gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + self.average_gain / self.average_loss)


class EmaRsiSwingSignal:
    """Return Pine-compatible long entry and signal-exit events from completed bars."""

    def __init__(self, *, ema_length: int, rsi_length: int, safety_ema_length: int) -> None:
        self.fast_ema = PineEma(ema_length)
        self.safety_ema = PineEma(safety_ema_length)
        self.rsi = PineRsi(rsi_length)
        self.previous_fast_ema: float | None = None
        self.previous_condition_source: float | None = None

    def update(self, *, indicator_source: float, condition_source: float, safety_source: float, close: float) -> str | None:
        """Return ENTER_LONG, EXIT_LONG, or None after updating all source indicators."""
        fast_ema = self.fast_ema.update(indicator_source)
        safety_ema = self.safety_ema.update(safety_source)
        self.rsi.update(indicator_source)
        event = None
        if fast_ema is not None and self.previous_fast_ema is not None and self.previous_condition_source is not None:
            crossed_under = self.previous_fast_ema >= self.previous_condition_source and fast_ema < condition_source
            crossed_over = self.previous_fast_ema <= self.previous_condition_source and fast_ema > condition_source
            if crossed_over:
                event = "EXIT_LONG"
            elif crossed_under and safety_ema is not None and close > safety_ema:
                event = "ENTER_LONG"
        if fast_ema is not None:
            self.previous_fast_ema = fast_ema
            self.previous_condition_source = condition_source
        return event


def protective_exit(*, reference_close: float, high: float, low: float, stop_loss: float, take_profit: float) -> str | None:
    """Return the prior bar's protective exit, using stop precedence on ambiguous bars."""
    if low <= reference_close * (1.0 - stop_loss):
        return "STOP_LOSS"
    if high >= reference_close * (1.0 + take_profit):
        return "TAKE_PROFIT"
    return None


def average_entry_stop_breached(*, average_entry: float, low: float, stop_loss_pct: float) -> bool:
    """Return whether a completed bar traded through the fixed stop below the actual long fill."""
    return low * 100.0 <= average_entry * (100.0 - stop_loss_pct)


class EmaRsiSwingSniperConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 434602 long-only EMA swing configuration.

    The legacy fixed 1.0 HYPE ``quantity`` is replaced by managed capital-fraction
    sizing: ``initial_capital * leverage * order_fraction`` is the target opening
    notional, capped by Runtime current equity, open exposure and reserved orders.
    """

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-INTERNAL"
    ema_length: PositiveInt = 50
    indicator_source: str = "close"
    condition_source: str = "high"
    rsi_length: PositiveInt = 25
    safety_ema_length: PositiveInt = 70
    safety_source: str = "close"
    stop_loss: PositiveFloat = 0.051
    take_profit: PositiveFloat = 0.096
    stop_loss_pct: PositiveFloat = 5.1
    warmup_days: PositiveInt = 4
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.000061133
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 7.6e-05


class EmaRsiSwingSniper(Strategy):
    """Trade the FMZ 434602 long setup with its moving protective offsets."""

    def __init__(self, config: EmaRsiSwingSniperConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.0001 <= config.stop_loss < 1.0:
            raise ValueError("stop_loss must be in [0.0001, 1)")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        for source in (config.indicator_source, config.condition_source, config.safety_source):
            if source not in PRICE_SOURCES:
                raise ValueError(f"Unsupported price source: {source}")
        self.signal_bar_type = config.bar_type
        self.instrument: Instrument | None = None
        self.signal = self._new_signal()
        self.exit_reference_close: float | None = None
        self._exit_pending = False

    def _new_signal(self) -> EmaRsiSwingSignal:
        """Return fresh indicator state for startup and engine resets."""
        return EmaRsiSwingSignal(
            ema_length=self.config.ema_length,
            rsi_length=self.config.rsi_length,
            safety_ema_length=self.config.safety_ema_length,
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
        if bar.bar_type == self.signal_bar_type and self.instrument is not None:
            self._process_bar(bar, allow_orders=True)

    def _process_bar(self, bar: Bar, *, allow_orders: bool) -> None:
        open_price = bar.open.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        event = self.signal.update(
            indicator_source=select_price(
                name=self.config.indicator_source,
                open_price=open_price,
                high=high,
                low=low,
                close=close,
            ),
            condition_source=select_price(
                name=self.config.condition_source,
                open_price=open_price,
                high=high,
                low=low,
                close=close,
            ),
            safety_source=select_price(
                name=self.config.safety_source,
                open_price=open_price,
                high=high,
                low=low,
                close=close,
            ),
            close=close,
        )
        if not allow_orders:
            return
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        # The fill-anchored stop runs first; it also protects a position found
        # after a restart, when the moving reference close is not yet known.
        if self._exit_pending or (is_long and self._average_stop_breached(low)):
            self._latch_risk_exit(is_long)
            return
        if is_long:
            risk_event = None
            if self.exit_reference_close is not None:
                risk_event = protective_exit(
                    reference_close=self.exit_reference_close,
                    high=high,
                    low=low,
                    stop_loss=self.config.stop_loss,
                    take_profit=self.config.take_profit,
                )
            if (event == "EXIT_LONG" or risk_event is not None) and not self._has_pending_orders():
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            self.exit_reference_close = close
            return
        self.exit_reference_close = None
        if event == "ENTER_LONG" and not self._has_pending_orders():
            self._enter_long(close)
            self.exit_reference_close = close

    def _average_stop_breached(self, low: float) -> bool:
        """Return whether the bar low crossed the stop below the actual average fill."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return False
        return average_entry_stop_breached(
            average_entry=float(positions[0].avg_px_open),
            low=low,
            stop_loss_pct=self.config.stop_loss_pct,
        )

    def _latch_risk_exit(self, is_long: bool) -> None:
        """Cancel orders and keep closing reduce-only until flat with no pending orders."""
        self._exit_pending = True
        self.exit_reference_close = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending_orders():
            self._exit_pending = False

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter_long(self, price: float) -> None:
        """Submit the source's single managed long entry with no pyramiding."""
        quantity = self._quantity(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY,
            quantity=quantity,
            reduce_only=False,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
        """Size one opening from the Runtime snapshot; never assume flat equity or zero reservations."""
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
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.exit_reference_close = None
        self._exit_pending = False
