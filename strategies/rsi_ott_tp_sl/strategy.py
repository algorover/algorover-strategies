from __future__ import annotations

from collections import deque
from datetime import timedelta
import math

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat
from nautilus_trader.config import PositiveInt
from nautilus_trader.model.data import Bar
from nautilus_trader.model.data import BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-ott-tp-sl"


class WilderAverage:
    """Track Pine's RMA seed and recursive updates."""

    def __init__(self, length: int) -> None:
        if length < 1:
            raise ValueError("RMA length must be positive")
        self.length = length
        self.seed: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if self.value is None:
            self.seed.append(value)
            if len(self.seed) == self.length:
                self.value = sum(self.seed) / self.length
        else:
            self.value = (self.value * (self.length - 1) + value) / self.length
        return self.value


class PineRsi:
    """Calculate Pine-compatible RSI from a completed price series."""

    def __init__(self, length: int) -> None:
        self.previous: float | None = None
        self.gains = WilderAverage(length)
        self.losses = WilderAverage(length)

    def update(self, value: float) -> float | None:
        if self.previous is None:
            self.previous = value
            return None
        change = value - self.previous
        self.previous = value
        gain = self.gains.update(max(change, 0.0))
        loss = self.losses.update(max(-change, 0.0))
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            return 100.0 if gain > 0.0 else 50.0
        return 100.0 - 100.0 / (1.0 + gain / loss)


def _sma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    return sum(values[-length:]) / length


def _wma(values: list[float], length: int) -> float | None:
    if len(values) < length:
        return None
    denominator = length * (length + 1) / 2.0
    return sum(value * weight for weight, value in enumerate(values[-length:], start=1)) / denominator


def _linreg(values: list[float], length: int, offset: int) -> float | None:
    if len(values) < length:
        return None
    window = values[-length:]
    if length == 1:
        return window[-1]
    x_mean = (length - 1) / 2.0
    y_mean = sum(window) / length
    denominator = sum((index - x_mean) ** 2 for index in range(length))
    slope = sum((index - x_mean) * (value - y_mean) for index, value in enumerate(window)) / denominator
    intercept = y_mean - slope * x_mean
    return intercept + slope * (length - 1 - offset)


def _cross_over(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    return current_a > current_b and previous_a <= previous_b


def _cross_under(current_a: float, previous_a: float, current_b: float, previous_b: float) -> bool:
    return current_a < current_b and previous_a >= previous_b


class RsiOttSignal:
    """Return the persistent LONG or SHORT regime defined by FMZ 428806."""

    SUPPORTED_MA_TYPES = {"SMA", "EMA", "WMA", "TMA", "VAR", "WWMA", "ZLEMA", "TSF"}

    def __init__(
        self,
        *,
        rsi_length: int,
        rsi_oversold: int,
        rsi_overbought: int,
        ott_period: int,
        ott_percent: float,
        ma_type: str,
        upper_coefficient: float,
        lower_coefficient: float,
    ) -> None:
        if rsi_length < 1 or ott_period < 1:
            raise ValueError("Indicator lengths must be positive")
        if ma_type not in self.SUPPORTED_MA_TYPES:
            raise ValueError(f"Unsupported OTT moving average type: {ma_type}")
        self.rsi = PineRsi(rsi_length)
        self.rsi_oversold = float(rsi_oversold)
        self.rsi_overbought = float(rsi_overbought)
        self.ott_period = ott_period
        self.ott_percent = ott_percent
        self.ma_type = ma_type
        self.upper_coefficient = upper_coefficient
        self.lower_coefficient = lower_coefficient
        self.sources: list[float] = []
        self.changes_up: deque[float] = deque(maxlen=9)
        self.changes_down: deque[float] = deque(maxlen=9)
        self.var_value = 0.0
        self.wwma_value = 0.0
        self.ema_value: float | None = None
        self.zlema_values: list[float] = []
        self.zlema_ema: float | None = None
        self.ott_values: deque[float] = deque(maxlen=3)
        self.previous_long_stop: float | None = None
        self.previous_short_stop: float | None = None
        self.direction = 1
        self.regime = "LONG"
        self.previous_rsi: float | None = None
        self.previous_lower: float | None = None
        self.previous_upper: float | None = None
        self.previous_source: float | None = None

    def update(self, *, source: float, rsi_source: float | None = None) -> str:
        """Consume one completed bar and return the current persistent regime."""
        rsi_value = self.rsi.update(source if rsi_source is None else rsi_source)
        moving_average = self._update_moving_average(source)
        lower: float | None = None
        upper: float | None = None
        if moving_average is not None:
            offset = moving_average * self.ott_percent * 0.01
            long_stop = moving_average - offset
            short_stop = moving_average + offset
            prior_long = long_stop if self.previous_long_stop is None else self.previous_long_stop
            prior_short = short_stop if self.previous_short_stop is None else self.previous_short_stop
            if moving_average > prior_long:
                long_stop = max(long_stop, prior_long)
            if moving_average < prior_short:
                short_stop = min(short_stop, prior_short)
            if self.direction == -1 and moving_average > prior_short:
                self.direction = 1
            elif self.direction == 1 and moving_average < prior_long:
                self.direction = -1
            middle = long_stop if self.direction == 1 else short_stop
            ott = middle * (200.0 + self.ott_percent) / 200.0 if moving_average > middle else middle * (200.0 - self.ott_percent) / 200.0
            self.previous_long_stop = long_stop
            self.previous_short_stop = short_stop
            self.ott_values.append(ott)
            if len(self.ott_values) == 3:
                delayed = self.ott_values[0]
                upper = delayed * (1.0 + self.upper_coefficient)
                lower = delayed * (1.0 - self.lower_coefficient)

        if (
            rsi_value is not None
            and lower is not None
            and upper is not None
            and self.previous_rsi is not None
            and self.previous_source is not None
            and self.previous_lower is not None
            and self.previous_upper is not None
        ):
            rsi_up = _cross_over(rsi_value, self.previous_rsi, self.rsi_oversold, self.rsi_oversold)
            rsi_down = _cross_under(rsi_value, self.previous_rsi, self.rsi_overbought, self.rsi_overbought)
            ott_up = _cross_over(source, self.previous_source, lower, self.previous_lower)
            ott_down = _cross_under(source, self.previous_source, upper, self.previous_upper)
            if rsi_up and ott_up:
                self.regime = "LONG"
            if rsi_down and ott_down:
                self.regime = "SHORT"

        if rsi_value is not None:
            self.previous_rsi = rsi_value
        if lower is not None and upper is not None:
            self.previous_lower = lower
            self.previous_upper = upper
        self.previous_source = source
        return self.regime

    def _update_moving_average(self, source: float) -> float | None:
        previous_source = self.sources[-1] if self.sources else source
        self.sources.append(source)
        self.changes_up.append(max(source - previous_source, 0.0))
        self.changes_down.append(max(previous_source - source, 0.0))
        alpha = 2.0 / (self.ott_period + 1.0)
        denominator = sum(self.changes_up) + sum(self.changes_down)
        cmo = 0.0 if denominator == 0.0 else (sum(self.changes_up) - sum(self.changes_down)) / denominator
        factor = alpha * abs(cmo)
        self.var_value = factor * source + (1.0 - factor) * self.var_value
        wwma_alpha = 1.0 / self.ott_period
        self.wwma_value = wwma_alpha * source + (1.0 - wwma_alpha) * self.wwma_value

        sma = _sma(self.sources, self.ott_period)
        if sma is not None:
            if self.ema_value is None:
                self.ema_value = sma
            else:
                self.ema_value = alpha * source + (1.0 - alpha) * self.ema_value
        lag = self.ott_period // 2 if self.ott_period % 2 == 0 else (self.ott_period - 1) // 2
        if len(self.sources) > lag:
            self.zlema_values.append(source + source - self.sources[-lag - 1])
        zlema_sma = _sma(self.zlema_values, self.ott_period)
        if zlema_sma is not None:
            if self.zlema_ema is None:
                self.zlema_ema = zlema_sma
            else:
                self.zlema_ema = alpha * self.zlema_values[-1] + (1.0 - alpha) * self.zlema_ema

        if self.ma_type == "VAR":
            return self.var_value
        if self.ma_type == "WWMA":
            return self.wwma_value
        if self.ma_type == "SMA":
            return sma
        if self.ma_type == "EMA":
            return self.ema_value
        if self.ma_type == "WMA":
            return _wma(self.sources, self.ott_period)
        if self.ma_type == "TMA":
            first_length = math.ceil(self.ott_period / 2)
            second_length = math.floor(self.ott_period / 2) + 1
            first_values = [value for end in range(first_length, len(self.sources) + 1) if (value := _sma(self.sources[:end], first_length)) is not None]
            return _sma(first_values, second_length)
        if self.ma_type == "ZLEMA":
            return self.zlema_ema
        current = _linreg(self.sources, self.ott_period, 0)
        prior = _linreg(self.sources, self.ott_period, 1)
        return None if current is None or prior is None else current + current - prior


class RegimeEntryGate:
    """Prevent same-regime re-entry after an entry or percentage exit."""

    def __init__(self) -> None:
        self.blocked_side: str | None = None

    def allows(self, side: str) -> bool:
        if self.blocked_side is not None and side != self.blocked_side:
            self.blocked_side = None
        return side != self.blocked_side

    def mark_entered(self, side: str) -> None:
        self.blocked_side = side


def source_price(bar: Bar, name: str) -> float:
    """Return one of the price sources exposed by the FMZ input."""
    open_price = bar.open.as_double()
    high = bar.high.as_double()
    low = bar.low.as_double()
    close = bar.close.as_double()
    sources = {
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
        return sources[name]
    except KeyError as exc:
        raise ValueError(f"Unsupported price source: {name}") from exc


class RsiOttTpSlConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """FMZ 428806 RSI and OTT bands execution configuration."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "2-HOUR-LAST-EXTERNAL"
    source: str = "close"
    rsi_length: PositiveInt = 6
    rsi_oversold: PositiveInt = 50
    rsi_overbought: PositiveInt = 50
    ott_period: PositiveInt = 1
    ott_percent: PositiveFloat = 5.0
    ma_type: str = "VAR"
    upper_coefficient: PositiveFloat = 0.01
    lower_coefficient: PositiveFloat = 0.01
    take_profit_pct: float = 0.0
    stop_loss_pct: PositiveFloat = 10.0
    enable_long: bool = True
    enable_short: bool = True
    warmup_days: PositiveInt = 2
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 10.0
    order_fraction: PositiveFloat = 0.0639393
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.0768


class RsiOttTpSl(Strategy):
    """Trade the persistent RSI and OTT regime from FMZ 428806.

    Strategy Refactor V3: every opening order goes through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (replacing the fixed
    ``quantity`` of 1 contract; ``order_fraction`` maps it at the benchmark-window median
    close). A regime change against an open position closes reduce-only first and opens
    only in ``on_position_closed`` once flat with nothing pending (the port reversed with one
    double-size netting order). The optional source stop was off by default;
    ``stop_loss_pct`` is now required and checked from the actual average fill on completed
    bars. It, or a net position without a strategy position record, cancels orders and
    latches reduce-only closes until actually flat with nothing pending; no entry on that
    path. The optional take-profit (0 disables) stays a single reduce-only close.
    """

    def __init__(self, config: RsiOttTpSlConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if not 0.0 <= config.take_profit_pct <= 100.0:
            raise ValueError("take_profit_pct must be between 0 and 100")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.1, 100)")
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta != requested.spec.timedelta:
            raise ValueError("input bar interval must match signal_bar_spec")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self.signal = self._new_signal()
        self.entry_gate = RegimeEntryGate()
        self._exit_pending = False
        self._deferred_entry: tuple[str, float] | None = None

    def _new_signal(self) -> RsiOttSignal:
        return RsiOttSignal(
            rsi_length=self.config.rsi_length,
            rsi_oversold=self.config.rsi_oversold,
            rsi_overbought=self.config.rsi_overbought,
            ott_period=self.config.ott_period,
            ott_percent=self.config.ott_percent,
            ma_type=self.config.ma_type,
            upper_coefficient=self.config.upper_coefficient,
            lower_coefficient=self.config.lower_coefficient,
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
        side = self.signal.update(
            source=bar.close.as_double(),
            rsi_source=source_price(bar, self.config.source),
        )
        if not allow_orders:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        in_position = (
            self.portfolio.is_net_long(instrument_id) or self.portfolio.is_net_short(instrument_id)
        )
        if self._exit_pending or (in_position and self._stop_hit(bar)):
            if self._latch_exit(in_position):
                return
        if self._has_pending_orders():
            return
        if self._take_profit_triggered(bar):
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._apply_regime(side, bar.close.as_double())

    def _has_pending_orders(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    _has_pending = _has_pending_orders

    def _stop_hit(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        for position in positions:
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _take_profit_triggered(self, bar: Bar) -> bool:
        """Return whether the completed bar touched the enabled percentage take-profit."""
        take_profit = float(self.config.take_profit_pct)
        if take_profit <= 0.0:
            return False
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        if not positions:
            return False
        position = positions[0]
        entry = float(position.avg_px_open)
        if position.is_long:
            return bar.high.as_double() * 100.0 >= entry * (100.0 + take_profit)
        return bar.low.as_double() * 100.0 <= entry * (100.0 - take_profit)

    def _apply_regime(self, side: str, price: float) -> None:
        entry_allowed = self.entry_gate.allows(side)
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        if side == "LONG" and not self.config.enable_long:
            if is_short:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if side == "SHORT" and not self.config.enable_short:
            if is_long:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if (side == "LONG" and is_long) or (side == "SHORT" and is_short):
            return
        if not entry_allowed:
            return
        if is_long or is_short:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending_orders():
            return
        self._enter(side, price)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _enter(self, side: str, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=OrderSide.BUY if side == "LONG" else OrderSide.SELL,
            quantity=quantity,
        )
        self.submit_order(order)
        self.entry_gate.mark_entered(side)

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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending_orders():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_reset(self) -> None:
        self.signal = self._new_signal()
        self.entry_gate = RegimeEntryGate()
        self._exit_pending = False
        self._deferred_entry = None
