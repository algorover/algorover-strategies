from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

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
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "qqe-ma-trend-following"


class QqeMaTrendFollowingConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    anchor_multiplier: PositiveInt = 4
    fast_ma_length: PositiveInt = 16
    medium_ma_length: PositiveInt = 21
    slow_ma_length: PositiveInt = 26
    rsi_length: PositiveInt = 14
    rsi_smoothing: PositiveInt = 8
    qqe_factor: PositiveFloat = 5.0
    rsi_threshold: PositiveFloat = 10.0
    trade_signal: str = "XC"
    close_signal: str = "XQ"
    filter_xq_by_threshold: bool = True
    use_ma_filter: bool = False
    use_direction_filter: bool = True
    first_signal_only: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 140
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.6392
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class _Ema:
    def __init__(self, length: int) -> None:
        self.alpha = 2.0 / (length + 1.0)
        self.value: float | None = None

    def update(self, value: float | None) -> float | None:
        if value is None:
            return self.value
        if self.value is None:
            self.value = value
        else:
            self.value = self.alpha * value + (1.0 - self.alpha) * self.value
        return self.value


class _Rsi:
    """Pine-compatible Wilder RSI initialized from the first full change window."""

    def __init__(self, length: int) -> None:
        self.length = length
        self.previous: float | None = None
        self.gains: list[float] = []
        self.losses: list[float] = []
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
            self.gains.append(gain)
            self.losses.append(loss)
            if len(self.gains) < self.length:
                return None
            self.average_gain = sum(self.gains) / self.length
            self.average_loss = sum(self.losses) / self.length
        else:
            weight = self.length - 1
            self.average_gain = (self.average_gain * weight + gain) / self.length
            self.average_loss = (self.average_loss * weight + loss) / self.length
        if self.average_loss == 0.0:
            return 50.0 if self.average_gain == 0.0 else 100.0
        strength = self.average_gain / self.average_loss
        return 100.0 - 100.0 / (1.0 + strength)


@dataclass(frozen=True)
class SignalSnapshot:
    x_long: int
    x_short: int
    zero_long: int
    zero_short: int
    channel_long: int
    channel_short: int
    long_filter: bool
    short_filter: bool
    x_threshold_filter: bool


class QqeMaCalculator:
    """Calculate the QQE bands, signal runs, and moving-average filters."""

    def __init__(self, config: QqeMaTrendFollowingConfig) -> None:
        self.config = config
        self.rsi = _Rsi(int(config.rsi_length))
        self.rsi_ema = _Ema(int(config.rsi_smoothing))
        wilders_length = int(config.rsi_length) * 2 - 1
        self.atr_ema = _Ema(wilders_length)
        self.atr_smoothing_ema = _Ema(wilders_length)
        self.fast_ma = _Ema(int(config.fast_ma_length))
        self.medium_ma = _Ema(int(config.medium_ma_length))
        self.slow_ma = _Ema(int(config.slow_ma_length))
        multiplier = int(config.anchor_multiplier)
        self.fast_ma_alt = _Ema(int(config.fast_ma_length) * multiplier)
        self.medium_ma_alt = _Ema(int(config.medium_ma_length) * multiplier)
        self.slow_ma_alt = _Ema(int(config.slow_ma_length) * multiplier)
        self.previous_rsi_index: float | None = None
        self.previous_long_band: float | None = None
        self.previous_previous_long_band: float | None = None
        self.previous_short_band: float | None = None
        self.previous_previous_short_band: float | None = None
        self.trend = 1
        self.medium_history: list[float] = []
        self.medium_alt_history: list[float] = []
        self.x_long = 0
        self.x_short = 0
        self.zero_long = 0
        self.zero_short = 0
        self.channel_long = 0
        self.channel_short = 0

    @staticmethod
    def _cross(a: float, previous_a: float, b: float, previous_b: float) -> bool:
        return (a > b and previous_a <= previous_b) or (a < b and previous_a >= previous_b)

    @staticmethod
    def _direction(value: float, history: list[float]) -> int:
        recent = history[-3:]
        if len(recent) < 3:
            return 0
        if value > max(recent):
            return 1
        if value < min(recent):
            return -1
        return 0

    def update(self, close: float) -> SignalSnapshot | None:
        fast_ma = self.fast_ma.update(close)
        medium_ma = self.medium_ma.update(close)
        slow_ma = self.slow_ma.update(close)
        fast_ma_alt = self.fast_ma_alt.update(close)
        medium_ma_alt = self.medium_ma_alt.update(close)
        self.slow_ma_alt.update(close)
        assert fast_ma is not None and medium_ma is not None and slow_ma is not None
        assert fast_ma_alt is not None and medium_ma_alt is not None
        direction = self._direction(medium_ma, self.medium_history)
        alt_direction = self._direction(medium_ma_alt, self.medium_alt_history)
        self.medium_history.append(medium_ma)
        self.medium_alt_history.append(medium_ma_alt)

        rsi_value = self.rsi.update(close)
        rsi_index = self.rsi_ema.update(rsi_value)
        if rsi_index is None:
            return None
        atr_rsi = None
        if self.previous_rsi_index is not None:
            atr_rsi = abs(self.previous_rsi_index - rsi_index)
        mean_atr_rsi = self.atr_ema.update(atr_rsi)
        smoothed_atr = self.atr_smoothing_ema.update(mean_atr_rsi)
        if smoothed_atr is None:
            self.previous_rsi_index = rsi_index
            return None

        delta = smoothed_atr * float(self.config.qqe_factor)
        new_short = rsi_index + delta
        new_long = rsi_index - delta
        if self.previous_long_band is None or self.previous_short_band is None:
            long_band = new_long
            short_band = new_short
        else:
            long_band = (
                max(self.previous_long_band, new_long)
                if self.previous_rsi_index is not None
                and self.previous_rsi_index > self.previous_long_band
                and rsi_index > self.previous_long_band
                else new_long
            )
            short_band = (
                min(self.previous_short_band, new_short)
                if self.previous_rsi_index is not None
                and self.previous_rsi_index < self.previous_short_band
                and rsi_index < self.previous_short_band
                else new_short
            )
            if (
                self.previous_rsi_index is not None
                and self.previous_previous_short_band is not None
                and self._cross(
                    rsi_index,
                    self.previous_rsi_index,
                    self.previous_short_band,
                    self.previous_previous_short_band,
                )
            ):
                self.trend = 1
            elif (
                self.previous_rsi_index is not None
                and self.previous_previous_long_band is not None
                and self._cross(
                    self.previous_long_band,
                    self.previous_previous_long_band,
                    rsi_index,
                    self.previous_rsi_index,
                )
            ):
                self.trend = -1
        fast_atr_rsi_line = long_band if self.trend == 1 else short_band
        self.x_long = self.x_long + 1 if fast_atr_rsi_line < rsi_index else 0
        self.x_short = self.x_short + 1 if fast_atr_rsi_line > rsi_index else 0
        self.zero_long = self.zero_long + 1 if rsi_index >= 50.0 else 0
        self.zero_short = self.zero_short + 1 if rsi_index < 50.0 else 0
        upper = 50.0 + float(self.config.rsi_threshold)
        lower = 50.0 - float(self.config.rsi_threshold)
        self.channel_long = self.channel_long + 1 if rsi_index > upper else 0
        self.channel_short = self.channel_short + 1 if rsi_index < lower else 0

        multiplier = int(self.config.anchor_multiplier)
        if multiplier == 1:
            ma_long = close > medium_ma and medium_ma > slow_ma and fast_ma > medium_ma
            ma_short = close < medium_ma and medium_ma < slow_ma and fast_ma < medium_ma
            directional_long = direction > 0
            directional_short = direction < 0
        else:
            ma_long = medium_ma > medium_ma_alt and close > fast_ma and fast_ma > medium_ma
            ma_short = medium_ma < medium_ma_alt and close < fast_ma and fast_ma < medium_ma
            directional_long = direction > 0 and alt_direction > 0 and close > medium_ma
            directional_short = direction < 0 and alt_direction < 0 and close < medium_ma
        long_filter = (not self.config.use_ma_filter or ma_long) and (
            not self.config.use_direction_filter or directional_long
        )
        short_filter = (not self.config.use_ma_filter or ma_short) and (
            not self.config.use_direction_filter or directional_short
        )
        snapshot = SignalSnapshot(
            x_long=self.x_long,
            x_short=self.x_short,
            zero_long=self.zero_long,
            zero_short=self.zero_short,
            channel_long=self.channel_long,
            channel_short=self.channel_short,
            long_filter=long_filter,
            short_filter=short_filter,
            x_threshold_filter=(not self.config.filter_xq_by_threshold or rsi_index > upper or rsi_index < lower),
        )
        self.previous_rsi_index = rsi_index
        self.previous_previous_long_band = self.previous_long_band
        self.previous_long_band = long_band
        self.previous_previous_short_band = self.previous_short_band
        self.previous_short_band = short_band
        return snapshot


class QqeMaSignalEngine:
    """Apply the Pine run-counter and flat/long/short lifecycle semantics."""

    def __init__(self, config: QqeMaTrendFollowingConfig) -> None:
        if config.trade_signal not in {"XC", "XQ", "XZ"}:
            raise ValueError("trade_signal must be XC, XQ, or XZ")
        if config.close_signal not in {"XC", "XQ", "XZ"}:
            raise ValueError("close_signal must be XC, XQ, or XZ")
        self.config = config
        self.previous: SignalSnapshot | None = None
        self.buy_counter = 0
        self.sell_counter = 0
        self.buy_run = 0
        self.sell_run = 0
        self.close_long_counter = 0
        self.close_short_counter = 0
        self.position_state = 0

    def _entry_event(self, snapshot: SignalSnapshot, long_side: bool) -> bool:
        if self.config.trade_signal == "XC":
            count = snapshot.channel_long if long_side else snapshot.channel_short
            return count == 1 and (snapshot.long_filter if long_side else snapshot.short_filter)
        if self.config.trade_signal == "XQ":
            count = snapshot.x_long if long_side else snapshot.x_short
            return (
                count == 1
                and (snapshot.long_filter if long_side else snapshot.short_filter)
                and snapshot.x_threshold_filter
            )
        count = snapshot.zero_long if long_side else snapshot.zero_short
        return count == 1 and (snapshot.long_filter if long_side else snapshot.short_filter)

    def _close_event(self, snapshot: SignalSnapshot, close_long: bool) -> bool:
        if self.config.close_signal == "XC":
            return (snapshot.channel_short if close_long else snapshot.channel_long) == 1
        if self.config.close_signal == "XZ":
            return (snapshot.zero_short if close_long else snapshot.zero_long) == 1
        x_count = snapshot.x_short if close_long else snapshot.x_long
        if self.config.trade_signal == "XQ":
            return x_count == 1
        zero_count = snapshot.zero_short if close_long else snapshot.zero_long
        channel_count = snapshot.channel_short if close_long else snapshot.channel_long
        return x_count == 1 or zero_count > 0 or channel_count == 1

    def update(self, snapshot: SignalSnapshot, execute: bool = True) -> str | None:
        previous = self.previous
        self.previous = snapshot
        if previous is None:
            return None
        self.buy_counter = self.buy_counter + 1 if self._entry_event(previous, True) else 0
        self.sell_counter = self.sell_counter + 1 if self._entry_event(previous, False) else 0
        self.buy_run = 0 if self.sell_counter > 0 else (
            self.buy_run + 1 if self.buy_counter == 1 or self.buy_run > 0 else self.buy_run
        )
        self.sell_run = 0 if self.buy_counter > 0 else (
            self.sell_run + 1 if self.sell_counter == 1 or self.sell_run > 0 else self.sell_run
        )
        buy = self.buy_run if self.config.first_signal_only else self.buy_counter
        sell = self.sell_run if self.config.first_signal_only else self.sell_counter
        self.close_long_counter = self.close_long_counter + 1 if self._close_event(snapshot, True) else 0
        self.close_short_counter = self.close_short_counter + 1 if self._close_event(snapshot, False) else 0
        if not execute:
            self.position_state = 0
            return None
        previous_state = self.position_state
        if previous_state == 0:
            self.position_state = 1 if buy == 1 else 2 if sell == 1 else 0
        elif previous_state == 1 and self.close_long_counter == 1:
            self.position_state = 0
        elif previous_state == 2 and self.close_short_counter == 1:
            self.position_state = 0
        if self.position_state == previous_state:
            return None
        if self.position_state == 1:
            return "enter_long"
        if self.position_state == 2:
            return "enter_short"
        return "close_long" if previous_state == 1 else "close_short"


class QqeMaTrendFollowing(Strategy):
    """Daily QQE trend following with the source moving-average direction filter.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); the legacy fixed 1 BTC
    order maps to ``order_fraction`` of ``initial_capital x leverage``. The source
    lifecycle is flat -> long/short -> flat, so entries only open when flat with no
    pending orders. The source has no loss exit, so ``stop_loss_pct`` from the actual
    average fill (``avg_px_open``) is checked on every completed bar; it cancels open
    orders and closes reduce-only, latching until flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, avg_px_open stop and
    exit latch.
    """

    def __init__(self, config: QqeMaTrendFollowingConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self._deferred_entry = None
        self.calculator = QqeMaCalculator(config)
        self.signals = QqeMaSignalEngine(config)

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=int(self.config.warmup_days))
        self.request_bars(self.config.bar_type, start=start)
        self.subscribe_bars(self.config.bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.config.bar_type:
            snapshot = self.calculator.update(data.close.as_double())
            if snapshot is not None:
                self.signals.update(snapshot, execute=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.config.bar_type or self.instrument is None:
            return
        snapshot = self.calculator.update(bar.close.as_double())
        # The signal engine advances every bar, including bars used by a risk exit.
        action = self.signals.update(snapshot) if snapshot is not None else None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            in_position = False
        if action in {"close_long", "close_short"}:
            if in_position:
                self.cancel_all_orders(self.config.instrument_id)
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if action not in {"enter_long", "enter_short"} or in_position or self._has_pending():
            # One position: an entry never adds to or nets against an open position.
            return
        side = OrderSide.BUY if action == "enter_long" else OrderSide.SELL
        self._enter(side, bar.close.as_double())

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=quantity,
                ),
            )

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
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _strategy_entry(self) -> float | None:
        """Actual average fill of the strategy position record, or None when missing."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """stop_loss_pct from the actual average fill; missing record means exit."""
        entry = self._strategy_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _qty(self, price: float):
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


    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.config.bar_type)

    def on_reset(self) -> None:
        self.calculator = QqeMaCalculator(self.config)
        self.signals = QqeMaSignalEngine(self.config)
        self._exit_pending = False
