from __future__ import annotations

from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection


def _simple_average(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    return sum(values[-period:]) / period


def _exponential_average(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    average = sum(values[:period]) / period
    alpha = 2.0 / (period + 1.0)
    for value in values[period:]:
        average = alpha * value + (1.0 - alpha) * average
    return average


def _wilder_average(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    average = sum(values[:period]) / period
    alpha = 1.0 / period
    for value in values[period:]:
        average = alpha * value + (1.0 - alpha) * average
    return average


def _weighted_average(values: list[float], period: int) -> float | None:
    if len(values) < period:
        return None
    window = values[-period:]
    denominator = period * (period + 1) / 2
    return sum((index + 1) * value for index, value in enumerate(window)) / denominator


def _moving_average(values: list[float], period: int, method: str) -> float | None:
    if method == "SMA":
        return _simple_average(values, period)
    if method == "EMA":
        return _exponential_average(values, period)
    if method == "RMA":
        return _wilder_average(values, period)
    if method == "WMA":
        return _weighted_average(values, period)
    raise ValueError(f"Unsupported ATR smoothing method: {method}")


def _rsi(closes: list[float], period: int) -> float | None:
    if len(closes) <= period:
        return None
    changes = [current - previous for previous, current in zip(closes, closes[1:])]
    gains = [max(change, 0.0) for change in changes]
    losses = [max(-change, 0.0) for change in changes]
    average_gain = _wilder_average(gains, period)
    average_loss = _wilder_average(losses, period)
    if average_gain is None or average_loss is None:
        return None
    if average_loss == 0.0:
        return 100.0 if average_gain > 0.0 else 50.0
    relative_strength = average_gain / average_loss
    return 100.0 - 100.0 / (1.0 + relative_strength)


def evaluate_fmz_signal(
    opens: list[float],
    highs: list[float],
    lows: list[float],
    closes: list[float],
    *,
    atr_period: int,
    atr_multiplier: float,
    atr_smoothing: str,
    fast_rsi_period: int,
    slow_rsi_period: int,
) -> int:
    """Return 1 for long, -1 for short, and 0 when the FMZ entry is inactive."""
    if not opens or not (len(opens) == len(highs) == len(lows) == len(closes)):
        return 0
    true_ranges: list[float] = []
    for index, (high, low) in enumerate(zip(highs, lows)):
        previous_close = closes[index - 1] if index > 0 else closes[index]
        true_ranges.append(max(high - low, abs(high - previous_close), abs(low - previous_close)))
    atr_band = _moving_average(true_ranges, atr_period, atr_smoothing)
    fast_rsi = _rsi(closes, fast_rsi_period)
    slow_rsi = _rsi(closes, slow_rsi_period)
    if atr_band is None or fast_rsi is None or slow_rsi is None:
        return 0
    lower_band = closes[-1] - atr_band * atr_multiplier
    upper_band = closes[-1] + atr_band * atr_multiplier
    if opens[-1] < lower_band and fast_rsi > slow_rsi:
        return 1
    if opens[-1] > upper_band and fast_rsi < slow_rsi:
        return -1
    return 0


STRATEGY_SLUG = "super-scalper-5-min-15-min"


class SuperScalper5Min15MinConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    atr_period: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.0
    atr_smoothing: str = "WMA"
    fast_ema_period: PositiveInt = 21
    slow_ema_period: PositiveInt = 65
    fast_rsi_period: PositiveInt = 25
    slow_rsi_period: PositiveInt = 100
    stop_loss_pct: PositiveFloat = 5.0
    warmup_days: PositiveInt = 1
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 1.0
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 1.0


class SuperScalper5Min15Min(Strategy):
    """Port the executable order semantics of FMZ strategy 365373.

    The source enters after an ATR-band candle move when fast RSI confirms the
    direction. Its EMA crosses are chart-only labels. The source calculates stop and
    target prices but never submits exit orders; positions stay open until an opposite
    entry reverses them, the added V3 ``stop_loss_pct`` loss exit fires, or the
    strategy stops.

    Opening orders go only through the shared managed capital-fraction decision with the
    Runtime exposure snapshot. An opposite signal closes the open position reduce-only
    first and defers the new entry until ``on_position_closed`` proves the account flat
    with no pending orders. The stop closes reduce-only when a signal bar breaches the
    percentage from the actual average entry price, then latches (cancel open orders,
    keep closing) until flat with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    stop_loss_pct loss exit and exit latch.
    """

    def __init__(self, config: SuperScalper5Min15MinConfig) -> None:
        super().__init__(config)
        if config.atr_smoothing not in {"RMA", "SMA", "EMA", "WMA"}:
            raise ValueError("atr_smoothing must be RMA, SMA, EMA, or WMA")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._opens: list[float] = []
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self._history_limit = max(config.atr_period, config.slow_rsi_period + 1)
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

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
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        long_sig, short_sig = self._advance(bar, trade=True)
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if self._has_pending():
            return
        if long_sig:
            side = OrderSide.BUY
        elif short_sig:
            side = OrderSide.SELL
        else:
            return
        if (side == OrderSide.BUY and is_long) or (side == OrderSide.SELL and is_short):
            return
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        self._append_bar(bar)
        if not trade:
            return False, False
        signal = evaluate_fmz_signal(
            self._opens,
            self._highs,
            self._lows,
            self._closes,
            atr_period=self.config.atr_period,
            atr_multiplier=self.config.atr_multiplier,
            atr_smoothing=self.config.atr_smoothing,
            fast_rsi_period=self.config.fast_rsi_period,
            slow_rsi_period=self.config.slow_rsi_period,
        )
        return signal == 1, signal == -1

    def _append_bar(self, bar: Bar) -> None:
        self._opens.append(bar.open.as_double())
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())
        if len(self._closes) > self._history_limit:
            self._opens.pop(0)
            self._highs.pop(0)
            self._lows.pop(0)
            self._closes.pop(0)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill, compared scaled by 100."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        entry = float(positions[0].avg_px_open)
        if entry <= 0.0:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._opens.clear()
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
