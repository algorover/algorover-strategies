from __future__ import annotations

from datetime import timedelta
from math import sqrt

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


STRATEGY_SLUG = "double-momentum-reversal-hybrid"


def reversal_state(
    *,
    close_two_bars_ago: float,
    close_one_bar_ago: float,
    close: float,
    fast_stochastic: float,
    slow_stochastic: float,
    level: float,
    previous: int,
) -> int:
    """Advance the persistent 123-reversal state by one completed bar."""
    if (
        close_two_bars_ago < close_one_bar_ago < close
        and fast_stochastic < slow_stochastic
        and fast_stochastic > level
    ):
        return 1
    if (
        close_two_bars_ago > close_one_bar_ago > close
        and fast_stochastic > slow_stochastic
        and fast_stochastic < level
    ):
        return -1
    return previous


def csi_state(*, csi: float, csi_average: float, previous: int) -> int:
    """Advance the persistent CSI state using the source inequality direction."""
    if csi < csi_average:
        return 1
    if csi > csi_average:
        return -1
    return previous


def combined_signal(*, reversal: int, csi: int, trade_reverse: bool) -> int:
    """Return an agreed direction, or zero when the two components disagree."""
    signal = reversal if reversal == csi and reversal in (-1, 1) else 0
    return -signal if trade_reverse else signal


def _sma(values: list[float | None], length: int) -> list[float | None]:
    result: list[float | None] = [None] * len(values)
    for index in range(length - 1, len(values)):
        window = values[index - length + 1 : index + 1]
        if all(value is not None for value in window):
            result[index] = sum(float(value) for value in window) / length
    return result


def _rma(values: list[float | None], length: int) -> list[float | None]:
    """Calculate Wilder's moving average with an SMA seed like Pine rma."""
    result: list[float | None] = [None] * len(values)
    seed: list[float] = []
    previous: float | None = None
    for index, value in enumerate(values):
        if value is None:
            seed.clear()
            previous = None
            continue
        numeric = float(value)
        if previous is None:
            seed.append(numeric)
            if len(seed) < length:
                continue
            previous = sum(seed[-length:]) / length
        else:
            previous = (previous * (length - 1) + numeric) / length
        result[index] = previous
    return result


def signal_series(
    *,
    highs: list[float],
    lows: list[float],
    closes: list[float],
    reversal_length: int,
    k_smoothing: int,
    d_length: int,
    level: float,
    point_value: float,
    margin: float,
    commission: float,
    csi_length: int,
    trade_reverse: bool,
) -> list[int]:
    """Calculate source-equivalent completed-bar position signals.

    The returned values are ``1`` for long, ``-1`` for short, and ``0`` for
    flat. ATR, directional movement, and ADX use Wilder smoothing. The CSI
    comparison intentionally uses levels rather than crossover events because
    that is what the Pine source executes.
    """
    if not (len(highs) == len(lows) == len(closes)):
        raise ValueError("highs, lows, and closes must have equal lengths")
    if min(reversal_length, k_smoothing, d_length, csi_length) < 1:
        raise ValueError("indicator lengths must be positive")
    if margin <= 0.0 or point_value <= 0.0 or commission <= -150.0:
        raise ValueError("CSI monetary inputs produce an invalid scale")

    count = len(closes)
    raw_stochastic: list[float | None] = [None] * count
    for index in range(reversal_length - 1, count):
        highest = max(highs[index - reversal_length + 1 : index + 1])
        lowest = min(lows[index - reversal_length + 1 : index + 1])
        spread = highest - lowest
        if spread != 0.0:
            raw_stochastic[index] = 100.0 * (closes[index] - lowest) / spread
    fast = _sma(raw_stochastic, k_smoothing)
    slow = _sma(fast, d_length)

    true_ranges: list[float | None] = []
    plus_dm: list[float | None] = []
    minus_dm: list[float | None] = []
    last_plus = 0.0
    last_minus = 0.0
    for index in range(count):
        if index == 0:
            true_ranges.append(highs[index] - lows[index])
            plus_dm.append(0.0)
            minus_dm.append(0.0)
            continue
        up = highs[index] - highs[index - 1]
        down = lows[index - 1] - lows[index]
        true_ranges.append(
            max(
                highs[index] - lows[index],
                abs(highs[index] - closes[index - 1]),
                abs(lows[index] - closes[index - 1]),
            ),
        )
        plus_dm.append(up if up > down and up > 0.0 else 0.0)
        minus_dm.append(down if down > up and down > 0.0 else 0.0)

    atr = _rma(true_ranges, csi_length)
    smoothed_plus = _rma(plus_dm, csi_length)
    smoothed_minus = _rma(minus_dm, csi_length)
    dx: list[float | None] = [None] * count
    for index in range(count):
        tr_value = atr[index]
        plus_value = smoothed_plus[index]
        minus_value = smoothed_minus[index]
        if tr_value is None or plus_value is None or minus_value is None:
            continue
        if tr_value == 0.0:
            plus = last_plus
            minus = last_minus
        else:
            plus = 100.0 * plus_value / tr_value
            minus = 100.0 * minus_value / tr_value
            last_plus = plus
            last_minus = minus
        total = plus + minus
        dx[index] = 100.0 * abs(plus - minus) / (1.0 if total == 0.0 else total)
    adx = _rma(dx, csi_length)

    scale = 100.0 * point_value / sqrt(margin) / (150.0 + commission)
    csi_values: list[float | None] = [None] * count
    for index in range(csi_length, count):
        if atr[index] is None or adx[index] is None or adx[index - csi_length] is None:
            continue
        adxr = (adx[index] + adx[index - csi_length]) * 0.5
        csi_values[index] = scale * atr[index] * adxr
    csi_average = _sma(csi_values, csi_length)

    reversal = 0
    csi = 0
    signals: list[int] = []
    for index in range(count):
        if index >= 2 and fast[index] is not None and slow[index] is not None:
            reversal = reversal_state(
                close_two_bars_ago=closes[index - 2],
                close_one_bar_ago=closes[index - 1],
                close=closes[index],
                fast_stochastic=fast[index],
                slow_stochastic=slow[index],
                level=level,
                previous=reversal,
            )
        if csi_values[index] is not None and csi_average[index] is not None:
            csi = csi_state(csi=csi_values[index], csi_average=csi_average[index], previous=csi)
        signals.append(
            combined_signal(reversal=reversal, csi=csi, trade_reverse=trade_reverse),
        )
    return signals


class DoubleMomentumReversalHybridConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    """Configuration for the 123-reversal and CSI agreement strategy."""

    instrument_id: InstrumentId
    bar_type: BarType
    signal_bar_spec: str = "1-HOUR-LAST-EXTERNAL"
    reversal_length: PositiveInt = 14
    k_smoothing: PositiveInt = 1
    d_length: PositiveInt = 3
    level: PositiveFloat = 50.0
    point_value: PositiveFloat = 50.0
    margin: PositiveFloat = 3000.0
    commission: float = 10.0
    csi_length: PositiveInt = 14
    trade_reverse: bool = False
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 3
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.639246
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.77


class DoubleMomentumReversalHybrid(Strategy):
    """Trade only when the persistent 123-reversal and CSI states agree.

    Strategy Refactor V3: the source fixed one-contract quantity is replaced by the
    shared managed capital-fraction decision with the Runtime exposure snapshot. An
    opposite agreed signal closes reduce-only first and opens the new side only from
    ``on_position_closed`` once the account is flat with no pending orders. The added
    ``stop_loss_pct`` loss exit (not in the source) closes reduce-only when a completed
    bar breaches the percentage from the actual average entry price, then latches
    (cancel open orders, keep closing) until flat with nothing pending.
    """

    def __init__(self, config: DoubleMomentumReversalHybridConfig) -> None:
        super().__init__(config)
        self._validate_config()
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        requested = BarType.from_str(f"{config.instrument_id}-{config.signal_bar_spec}")
        if config.bar_type.spec.timedelta == requested.spec.timedelta:
            self.signal_bar_type = config.bar_type
            self.composite_bar_type = None
        else:
            self.signal_bar_type = requested
            source_spec = str(config.bar_type).removeprefix(f"{config.instrument_id}-")
            source_prefix, _, source_origin = source_spec.rsplit("-", 2)
            self.composite_bar_type = BarType.from_str(
                f"{self.signal_bar_type}@{source_prefix}-{source_origin}",
            )
        self._validate_warmup()
        self._highs: list[float] = []
        self._lows: list[float] = []
        self._closes: list[float] = []
        self._last_ts = -1
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def _validate_config(self) -> None:
        if self.config.commission <= -150.0:
            raise ValueError("commission must be greater than -150")
        if self.config.level > 100.0:
            raise ValueError("level must be less than or equal to 100")

    def _required_bars(self) -> int:
        reversal_bars = self.config.reversal_length + self.config.k_smoothing + self.config.d_length - 2
        csi_bars = 4 * self.config.csi_length - 2
        return max(reversal_bars, csi_bars)

    def _validate_warmup(self) -> None:
        required = self.signal_bar_type.spec.timedelta * self._required_bars()
        available = timedelta(days=self.config.warmup_days)
        if available < required:
            raise ValueError(f"warmup_days only provides {available}, need at least {required}")

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        if self.composite_bar_type is None:
            self.request_bars(self.signal_bar_type, start=start)
            self.subscribe_bars(self.signal_bar_type)
        else:
            self.request_aggregated_bars([self.composite_bar_type], start=start)
            self.subscribe_bars(self.composite_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._append_bar(data)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        if not self._append_bar(bar):
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        instrument_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(instrument_id)
        is_short = self.portfolio.is_net_short(instrument_id)
        in_position = is_long or is_short
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if len(self._closes) < self._required_bars() or self._has_pending():
            return
        signal = self._latest_signal()
        if signal == 0:
            if in_position:
                self.close_all_positions(instrument_id, reduce_only=True)
            return
        if (signal == 1 and is_long) or (signal == -1 and is_short):
            return
        side = OrderSide.BUY if signal == 1 else OrderSide.SELL
        close = bar.close.as_double()
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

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

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _append_bar(self, bar: Bar) -> bool:
        timestamp = int(bar.ts_event)
        if timestamp <= self._last_ts:
            return False
        self._last_ts = timestamp
        self._highs.append(bar.high.as_double())
        self._lows.append(bar.low.as_double())
        self._closes.append(bar.close.as_double())
        return True

    def _latest_signal(self) -> int:
        return signal_series(
            highs=self._highs,
            lows=self._lows,
            closes=self._closes,
            reversal_length=self.config.reversal_length,
            k_smoothing=self.config.k_smoothing,
            d_length=self.config.d_length,
            level=float(self.config.level),
            point_value=float(self.config.point_value),
            margin=float(self.config.margin),
            commission=float(self.config.commission),
            csi_length=self.config.csi_length,
            trade_reverse=self.config.trade_reverse,
        )[-1]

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
        order = self.order_factory.market(
            instrument_id=self.config.instrument_id,
            order_side=side,
            quantity=quantity,
        )
        self.submit_order(order)

    def _quantity(self, price: float):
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
        self.unsubscribe_bars(self.composite_bar_type or self.signal_bar_type)
        self._reset_state()

    def on_reset(self) -> None:
        self._reset_state()

    def _reset_state(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._last_ts = -1
        self._exit_pending = False
        self._deferred_entry = None
