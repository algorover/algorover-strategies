from __future__ import annotations

from collections import deque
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

STRATEGY_SLUG = "volume-sum-oscillator-trend-long"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _rising(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    seq = list(values)[-(length + 1) :]
    return all(seq[i] < seq[i + 1] for i in range(length))


def _falling(values: deque[float], length: int) -> bool:
    if len(values) < length + 1:
        return False
    seq = list(values)[-(length + 1) :]
    return all(seq[i] > seq[i + 1] for i in range(length))


class VolumeSumOscillatorTrendLongConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    vol_length: PositiveInt = 34
    vol_smooth: PositiveInt = 200
    vol_rise_len: PositiveInt = 21
    vol_fall_len: PositiveInt = 13
    threshold: PositiveFloat = 1.0
    threshold2: PositiveFloat = 1.2
    direction: PositiveInt = 13
    warmup_days: PositiveInt = 30
    stop_loss_pct: PositiveFloat = 5.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class VolumeSumOscillatorTrendLong(Strategy):
    """Long-only volume-sum oscillator with price-trend filter and dual thresholds.

    FMZ index 3414 (Volume-based-Trend-Following-Trading-Strategy.md). Pine computes
    ``volsum = sum(volume, vol_length) / (sum(volume, vol_smooth) / (vol_smooth / vol_length))``,
    enters long via a state machine when volume rises or crosses ``threshold`` with
    ``close > close[direction]``, and closes on state reset or ``threshold2`` cross with
    weaker price trend. Short state paths affect the machine only; executable Pine has
    ``strategy.entry('BUY')`` / ``strategy.close('BUY')`` only.     Source ``period: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Review 2026-08-14: fixed ``rising``/``falling`` strict-inequality direction to match
    Pine ``rising(x,n)`` / ``falling(x,n)`` (current bar highest/lowest over *n* steps).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``).
    Added loss exit (not in the source): a completed-bar breach of ``stop_loss_pct`` from
    the actual average fill (``avg_px_open``) cancels open orders and closes reduce-only
    through a persistent latch until flat with nothing pending; a position without a
    strategy record is closed the same way.
    Long only: entries only while flat with nothing pending.
    """

    def __init__(self, config: VolumeSumOscillatorTrendLongConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        smooth = int(config.vol_smooth)
        self._volumes: deque[float] = deque(maxlen=smooth)
        self._volsums: deque[float] = deque(maxlen=max(int(config.vol_rise_len), int(config.vol_fall_len)) + 2)
        self._closes: deque[float] = deque(maxlen=int(config.direction) + 2)
        self._prev_volsum: float | None = None
        self._state = 0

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
        # A deferred flip entry belongs to the bar that produced it only.
        self._deferred_entry = None
        signals = self._advance(bar, trade=True)
        close = bar.close.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        risk_exit = in_position and self._loss_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or risk_exit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = False
        if signals is None or self._has_pending():
            return
        long_entry, long_close = signals
        if long_close and is_long:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif long_entry and not is_long:
            self._enter(OrderSide.BUY, close)

    def _volsum(self) -> float | None:
        vols = list(self._volumes)
        vl = int(self.config.vol_length)
        vs = int(self.config.vol_smooth)
        if len(vols) < vs:
            return None
        short_sum = sum(vols[-vl:])
        long_sum = sum(vols)
        if long_sum == 0.0:
            return None
        return short_sum / (long_sum / (vs / vl))

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        volume = bar.volume.as_double()
        close = bar.close.as_double()
        self._volumes.append(volume)
        self._closes.append(close)
        volsum = self._volsum()
        if volsum is None or len(self._closes) <= int(self.config.direction):
            return None

        prev_volsum = self._prev_volsum
        self._volsums.append(volsum)
        self._prev_volsum = volsum
        if prev_volsum is None:
            return None

        direction = int(self.config.direction)
        close_dir = self._closes[-1 - direction]
        threshold = float(self.config.threshold)
        threshold2 = float(self.config.threshold2)

        long_entry_sig = (
            _rising(self._volsums, int(self.config.vol_rise_len))
            or _crossed_over(prev_volsum, threshold, volsum, threshold)
        ) and close > close_dir
        short_entry_sig = (
            _rising(self._volsums, int(self.config.vol_rise_len))
            or _crossed_over(prev_volsum, threshold, volsum, threshold)
        ) and close < close_dir
        long_exit1 = _falling(self._volsums, int(self.config.vol_fall_len))
        short_exit1 = long_exit1
        long_exit2 = _crossed_over(prev_volsum, threshold2, volsum, threshold2) and close < close_dir

        prev_state = self._state
        state = prev_state
        if prev_state == 0:
            if long_entry_sig:
                state = 1
            elif short_entry_sig:
                state = 2
        elif prev_state == 1:
            if short_entry_sig or long_exit1:
                state = 0
        elif prev_state == 2:
            if long_entry_sig or short_exit1:
                state = 0
        self._state = state

        long_condition = state == 1 and close > close_dir
        close_condition = state == 0 or long_exit2
        if not trade:
            return long_condition, close_condition
        return long_condition, close_condition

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

    def _fill_price(self) -> float | None:
        """Actual average fill of the open strategy position (restart-safe)."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _loss_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent loss exit from the actual average fill; restart-safe (no local state)."""
        entry = self._fill_price()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._exit_pending = False
        self._deferred_entry = None
        self._volumes.clear()
        self._volsums.clear()
        self._closes.clear()
        self._prev_volsum = None
        self._state = 0
