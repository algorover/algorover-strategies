from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import exp, pow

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
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "kernel-ma-ribbon-confirm-flip"


class WilderAtr:
    def __init__(self, period: int) -> None:
        self.period = period
        self.value: float | None = None
        self._seed: list[float] = []
        self._previous_close: float | None = None

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> float | None:
        true_range = high - low
        if self._previous_close is not None:
            true_range = max(
                true_range,
                abs(high - self._previous_close),
                abs(low - self._previous_close),
            )
        if self.value is None:
            self._seed.append(true_range)
            if len(self._seed) == self.period:
                self.value = sum(self._seed) / self.period
        else:
            self.value = ((self.period - 1) * self.value + true_range) / self.period
        self._previous_close = close
        return self.value

    def reset(self) -> None:
        self.value = None
        self._seed.clear()
        self._previous_close = None


def _beta_kernel(length: int, alpha: float, beta: float) -> list[float]:
    raw = []
    total = 0.0
    denom = max(length - 1, 1)
    for i in range(length):
        x = i / denom
        w = pow(x, alpha - 1.0) * pow(1.0 - x, beta - 1.0)
        raw.append(w)
        total += w
    return [w / total for w in raw]


def _gaussian_kernel(length: int, bandwidth: float) -> list[float]:
    raw = []
    total = 0.0
    denom = max(length - 1, 1)
    for i in range(length):
        x = i / denom
        w = exp(-0.5 * pow((x - 0.5) / bandwidth, 2))
        raw.append(w)
        total += w
    return [w / total for w in raw]


def _epanechnikov_kernel(length: int, bandwidth: float) -> list[float]:
    raw = []
    total = 0.0
    denom = max(length - 1, 1)
    for i in range(length):
        x = i / denom
        w = max(0.0, 1.0 - pow((x - 0.5) / bandwidth, 2))
        raw.append(w)
        total += w
    return [w / total for w in raw]


def _kernel_ma(closes: deque[float], kernel: list[float], length: int) -> float | None:
    if len(closes) < length:
        return None
    total = 0.0
    for i in range(length):
        total += closes[-(i + 1)] * kernel[i]
    return total


class _MaSpec:
    def __init__(
        self,
        *,
        length: int,
        kernel_type: str,
        alpha: float,
        beta: float,
        bandwidth: float,
    ) -> None:
        self.length = length
        if kernel_type == "Beta":
            self.kernel = _beta_kernel(length, alpha, beta)
        elif kernel_type == "Gaussian":
            self.kernel = _gaussian_kernel(length, bandwidth)
        else:
            self.kernel = _epanechnikov_kernel(length, bandwidth)


class KernelMaRibbonConfirmFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ma_crossovers_required: PositiveInt = 3
    use_rsi_filter: bool = True
    rsi_length: PositiveInt = 7
    rsi_overbought: PositiveInt = 60
    rsi_oversold: PositiveInt = 40
    use_trend_strength_filter: bool = True
    trend_strength_length: PositiveInt = 7
    trend_strength_ma: PositiveInt = 1
    min_trend_strength: float = 0.5
    max_trend_strength: float = 0.5
    trend_confirmation_period: PositiveInt = 4
    use_trailing_stop: bool = True
    trailing_stop_activation_pct: PositiveFloat = 0.02
    trailing_stop_offset_pct: PositiveFloat = 0.01
    use_atr_trailing_stop: bool = True
    atr_trailing_stop_length: PositiveInt = 1
    atr_trailing_stop_mult: PositiveFloat = 200.0
    use_atr_take_profit: bool = False
    atr_take_profit_length: PositiveInt = 14
    atr_take_profit_multiplier: PositiveFloat = 3.0
    use_hard_stop_loss: bool = False
    hard_stop_loss_pct: float = 0.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 300
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37


class KernelMaRibbonConfirmFlip(Strategy):
    """Five kernel-smoothed MAs with RSI/trend-strength confirmation and trailing exits.

    FMZ index 3475 (Adaptive-Trend-Following-System-with-Kernel-Smoothed-Multiple-Moving-Averages.md).
    Entry when MA ribbon alignment, RSI, trend-strength, and confirmation period align.
    Exits via percentage and ATR trailing stops (Pine defaults). Source ``period: 1d`` →
    ``1-DAY-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot. An opposite confirmed signal closes the
    open position reduce-only first and defers the new side until ``on_position_closed``
    proves the account flat with no pending orders. The preset ATR trail (200 x ATR(1))
    is effectively inert and the percent trail activates only in profit, so an added
    ``stop_loss_pct`` loss exit (not in the source) checks each completed bar against the
    actual average entry price. Stop, trailing and take-profit exits cancel open orders
    and close reduce-only through a persistent latch until flat with nothing pending; no
    entry on that path. After a restart the trailing reference is rebuilt from
    ``avg_px_open``; a net position without a strategy position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: KernelMaRibbonConfirmFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float, float | None] | None = None
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._closes: deque[float] = deque(maxlen=260)
        self._ma_specs = [
            _MaSpec(length=20, kernel_type="Beta", alpha=3.0, beta=3.0, bandwidth=0.3),
            _MaSpec(length=100, kernel_type="Gaussian", alpha=3.0, beta=3.0, bandwidth=0.3),
            _MaSpec(length=150, kernel_type="Epanechnikov", alpha=3.0, beta=3.0, bandwidth=0.3),
            _MaSpec(length=200, kernel_type="Beta", alpha=3.0, beta=3.0, bandwidth=0.3),
            _MaSpec(length=250, kernel_type="Gaussian", alpha=3.0, beta=3.0, bandwidth=0.3),
        ]
        self._rsi = RelativeStrengthIndex(int(config.rsi_length))
        self._trend_rsi = RelativeStrengthIndex(int(config.trend_strength_length))
        self._atr_trail = WilderAtr(int(config.atr_trailing_stop_length))
        self._atr_tp = WilderAtr(int(config.atr_take_profit_length))
        self._long_confirm = 0
        self._short_confirm = 0
        self._long_trail: float | None = None
        self._short_trail: float | None = None
        self._entry_price: float | None = None
        self._take_profit: float | None = None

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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        state = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short

        exit_hit = False
        if in_position and not self._exit_pending:
            entry = self._position_entry()
            if entry is None:
                # Net position without a strategy position record: exit rather than hold unprotected.
                exit_hit = True
            else:
                if self._entry_price is None:
                    # Restart: rebuild the trailing reference from the actual average fill.
                    self._entry_price = entry
                exit_hit = self._stop_hit(entry, high, low, is_long=is_long)
                if not exit_hit and is_long:
                    self._update_long_trail(close)
                    stop = self._long_trail
                    exit_hit = (stop is not None and low <= stop) or (
                        self._take_profit is not None and high >= self._take_profit
                    )
                elif not exit_hit:
                    self._update_short_trail(close)
                    stop = self._short_trail
                    exit_hit = (stop is not None and high >= stop) or (
                        self._take_profit is not None and low <= self._take_profit
                    )
        if self._exit_pending or exit_hit:
            self._reset_trail_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if state is None:
            return

        if state["long"] and self.config.allow_long and not self._has_pending():
            if is_short:
                # Close the short first; open the long only once actually flat.
                self._deferred_entry = (OrderSide.BUY, close, state["atr_tp"])
                self._reset_trail_state()
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_long:
                self._enter(OrderSide.BUY, close)
                self._on_entry(close, long=True, atr_tp=state["atr_tp"])
        elif state["short"] and self.config.allow_short and not self._has_pending():
            if is_long:
                self._deferred_entry = (OrderSide.SELL, close, state["atr_tp"])
                self._reset_trail_state()
                self.close_all_positions(trade_id, reduce_only=True)
            elif not is_short:
                self._enter(OrderSide.SELL, close)
                self._on_entry(close, long=False, atr_tp=state["atr_tp"])

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price, atr_tp = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)
        self._on_entry(price, long=side == OrderSide.BUY, atr_tp=atr_tp)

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

    def _position_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _stop_hit(self, entry: float, high: float, low: float, *, is_long: bool) -> bool:
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _on_entry(self, close: float, *, long: bool, atr_tp: float | None) -> None:
        self._entry_price = close
        self._long_trail = None
        self._short_trail = None
        self._take_profit = None
        if self.config.use_atr_take_profit and atr_tp is not None:
            mult = float(self.config.atr_take_profit_multiplier)
            self._take_profit = close + atr_tp * mult if long else close - atr_tp * mult

    def _reset_trail_state(self) -> None:
        self._long_trail = None
        self._short_trail = None
        self._entry_price = None
        self._take_profit = None

    def _update_long_trail(self, close: float) -> None:
        if self._entry_price is None:
            return
        if self.config.use_trailing_stop:
            activation = float(self.config.trailing_stop_activation_pct)
            offset = float(self.config.trailing_stop_offset_pct)
            if close > self._entry_price * (1.0 + activation):
                candidate = close * (1.0 - offset)
                if self._long_trail is None or candidate > self._long_trail:
                    self._long_trail = candidate
        if self.config.use_atr_trailing_stop and self._atr_trail.value is not None:
            candidate = close - float(self.config.atr_trailing_stop_mult) * self._atr_trail.value
            if self._long_trail is None or candidate > self._long_trail:
                self._long_trail = candidate

    def _update_short_trail(self, close: float) -> None:
        if self._entry_price is None:
            return
        if self.config.use_trailing_stop:
            activation = float(self.config.trailing_stop_activation_pct)
            offset = float(self.config.trailing_stop_offset_pct)
            if close < self._entry_price * (1.0 - activation):
                candidate = close * (1.0 + offset)
                if self._short_trail is None or candidate < self._short_trail:
                    self._short_trail = candidate
        if self.config.use_atr_trailing_stop and self._atr_trail.value is not None:
            candidate = close + float(self.config.atr_trailing_stop_mult) * self._atr_trail.value
            if self._short_trail is None or candidate < self._short_trail:
                self._short_trail = candidate

    def _advance(self, bar: Bar, *, trade: bool):
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._closes.append(close)
        self._rsi.update_raw(close)
        self._atr_trail.update(high, low, close)
        self._atr_tp.update(high, low, close)

        mas: list[float] = []
        for spec in self._ma_specs:
            value = _kernel_ma(self._closes, spec.kernel, spec.length)
            if value is None:
                return None
            mas.append(value)

        ma_index = int(self.config.trend_strength_ma) - 1
        self._trend_rsi.update_raw(mas[ma_index])
        if not self._rsi.initialized or not self._trend_rsi.initialized:
            return None

        long_cross = sum(1 for i in range(4) if mas[i] > mas[i + 1])
        short_cross = sum(1 for i in range(4) if mas[i] < mas[i + 1])
        long_cross_ok = long_cross >= int(self.config.ma_crossovers_required)
        short_cross_ok = short_cross >= int(self.config.ma_crossovers_required)

        rsi_value = float(self._rsi.value)
        long_rsi = (not self.config.use_rsi_filter) or (rsi_value < int(self.config.rsi_oversold))
        short_rsi = (not self.config.use_rsi_filter) or (rsi_value > int(self.config.rsi_overbought))

        trend_strength = float(self._trend_rsi.value) / 100.0
        long_ts = (not self.config.use_trend_strength_filter) or (
            trend_strength >= float(self.config.min_trend_strength)
        )
        short_ts = (not self.config.use_trend_strength_filter) or (
            trend_strength <= float(self.config.max_trend_strength)
        )

        if long_cross_ok and long_rsi and long_ts:
            self._long_confirm += 1
            self._short_confirm = 0
        else:
            self._long_confirm = 0
        if short_cross_ok and short_rsi and short_ts:
            self._short_confirm += 1
            self._long_confirm = 0
        else:
            self._short_confirm = 0

        confirmed_long = self._long_confirm >= int(self.config.trend_confirmation_period)
        confirmed_short = self._short_confirm >= int(self.config.trend_confirmation_period)
        if not trade:
            return None
        return {
            "long": confirmed_long,
            "short": confirmed_short,
            "atr_tp": self._atr_tp.value,
        }

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._closes.clear()
        self._rsi.reset()
        self._trend_rsi.reset()
        self._atr_trail.reset()
        self._atr_tp.reset()
        self._long_confirm = 0
        self._short_confirm = 0
        self._reset_trail_state()
        self._exit_pending = False
        self._deferred_entry = None
