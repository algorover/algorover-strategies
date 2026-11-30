from __future__ import annotations

from collections import deque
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
from nautilus_trader.indicators import (
    ExponentialMovingAverage,
    MovingAverageType,
    RelativeStrengthIndex,
    SimpleMovingAverage,
)
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "qqe-thresh-ma-dir-filter"


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _rising(values: deque[float]) -> bool:
    if len(values) < 2:
        return False
    seq = list(values)
    return all(seq[i] > seq[i - 1] for i in range(1, len(seq)))


def _falling(values: deque[float]) -> bool:
    if len(values) < 2:
        return False
    seq = list(values)
    return all(seq[i] < seq[i - 1] for i in range(1, len(seq)))


class _FastQqe:
    """Pine Fast ATR QQE block from JustUncleL QQE Cross v1.1."""

    def __init__(self, rsi_len: int, smooth: int, qqe_factor: float) -> None:
        self._wilders = rsi_len * 2 - 1
        self._qqe_factor = qqe_factor
        self._rsi = RelativeStrengthIndex(rsi_len, ma_type=MovingAverageType.WILDER)
        self._rs_index_ema = ExponentialMovingAverage(smooth)
        self._atr_rsi_ema = ExponentialMovingAverage(self._wilders)
        self._ma_atr_ema = ExponentialMovingAverage(self._wilders)
        self._prev_rs_index: float | None = None
        self._long_band: float | None = None
        self._short_band: float | None = None
        self._trend = 1
        self._prev_long_band: float | None = None
        self._prev_short_band: float | None = None
        self.rs_index: float | None = None
        self.fast_tl: float | None = None
        self._initialized = False

    def update(self, close: float) -> bool:
        self._rsi.update_raw(close)
        if not self._rsi.initialized:
            return False
        self._rs_index_ema.update_raw(float(self._rsi.value))
        if not self._rs_index_ema.initialized:
            return False
        rs_index = float(self._rs_index_ema.value)
        if self._prev_rs_index is None:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        atr_rsi = abs(self._prev_rs_index - rs_index)
        self._atr_rsi_ema.update_raw(atr_rsi)
        if not self._atr_rsi_ema.initialized:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        self._ma_atr_ema.update_raw(float(self._atr_rsi_ema.value))
        if not self._ma_atr_ema.initialized:
            self._prev_rs_index = rs_index
            self.rs_index = rs_index
            return False
        delta = float(self._ma_atr_ema.value) * self._qqe_factor
        new_short = rs_index + delta
        new_long = rs_index - delta
        prev_long = self._long_band
        prev_short = self._short_band
        if (
            prev_long is not None
            and self._prev_rs_index > prev_long
            and rs_index > prev_long
        ):
            long_band = max(prev_long, new_long)
        else:
            long_band = new_long
        if (
            prev_short is not None
            and self._prev_rs_index < prev_short
            and rs_index < prev_short
        ):
            short_band = min(prev_short, new_short)
        else:
            short_band = new_short
        if prev_short is not None and _crossed_over(self._prev_rs_index, prev_short, rs_index, prev_short):
            self._trend = 1
        elif prev_long is not None and _crossed_over(prev_long, self._prev_rs_index, prev_long, rs_index):
            self._trend = -1
        self._prev_long_band = prev_long
        self._prev_short_band = prev_short
        self._long_band = long_band
        self._short_band = short_band
        self._prev_rs_index = rs_index
        self.rs_index = rs_index
        self.fast_tl = long_band if self._trend == 1 else short_band
        self._initialized = True
        return True

    @property
    def initialized(self) -> bool:
        return self._initialized

    def reset(self) -> None:
        self._rsi.reset()
        self._rs_index_ema.reset()
        self._atr_rsi_ema.reset()
        self._ma_atr_ema.reset()
        self._prev_rs_index = None
        self._long_band = None
        self._short_band = None
        self._trend = 1
        self._prev_long_band = None
        self._prev_short_band = None
        self.rs_index = None
        self.fast_tl = None
        self._initialized = False


class QqeThreshMaDirFilterConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 8
    medium_ma_period: PositiveInt = 20
    slow_ma_period: PositiveInt = 50
    rsi_length: PositiveInt = 6
    rsi_smoothing: PositiveInt = 3
    qqe_factor: PositiveFloat = 2.618
    rsi_threshold: PositiveFloat = 10.0
    use_ma_filter: bool = False
    use_direction_filter: bool = True
    direction_lookback: PositiveInt = 3
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 60
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class QqeThreshMaDirFilter(Strategy):
    """QQE threshold channel entries with MA direction filter.

    FMZ index 3640 (Fast-QQE-Crossover-Trading-Strategy-Based-on-Trend-Filter.md).
    Long on ``RSIndex > 50+threshold`` with directional filter (``rising(EMA20,3)``
    and ``close > SMA50``); short on ``RSIndex < 50-threshold`` mirror. Exit on
    medium-MA direction change. Pine ``trail_points=100`` omitted (offset default
    0 → ``na``, trail disabled). Source ``period: 5m`` → ``5-MINUTE-LAST-EXTERNAL``.

    2026-08-17: RSI uses Wilder; ``rising/falling`` else branch is direction=0
    (not sticky); same-bar direction change nets flat after Pine entry-then-close.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``). A reversal closes the open
    position reduce-only first and opens only in ``on_position_closed`` once flat with
    no pending orders. The source has no loss exit, so ``stop_loss_pct`` from the actual
    average fill (``avg_px_open``) is checked on every completed signal bar; it cancels
    open orders and closes reduce-only, latching until flat with nothing pending. A net
    position without a strategy position record is closed through the same latch.
    Known port limitation (unchanged by owner decision): ``RSIndex`` is the Nautilus
    0–1 RSI compared with 0–100 thresholds, so long entries never fire.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open reversal,
    avg_px_open stop and exit latch.
    """

    def __init__(self, config: QqeThreshMaDirFilterConfig) -> None:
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
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.signal_bar_type = config.bar_type
        self._qqe = _FastQqe(
            int(config.rsi_length),
            int(config.rsi_smoothing),
            float(config.qqe_factor),
        )
        self._ma_fast = ExponentialMovingAverage(int(config.fast_ma_period))
        self._ma_medium = ExponentialMovingAverage(int(config.medium_ma_period))
        self._ma_slow = SimpleMovingAverage(int(config.slow_ma_period))
        self._medium_hist: deque[float] = deque(maxlen=int(config.direction_lookback) + 1)
        self._qqe_clong_streak = 0
        self._qqe_cshort_streak = 0
        self._buy_streak = 0
        self._sell_streak = 0
        self._direction = 0
        self._prev_direction: int | None = None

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
        signals = self._advance(bar, trade=True)
        # A deferred reversal entry belongs to the bar that produced it only.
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
        if signals is None:
            return
        long_entry, dir_changed, short_entry, _ = signals
        close = bar.close.as_double()

        # Pine ``strategy.entry`` then ``strategy.close`` on direction change:
        # a same-bar entry is immediately closed → net flat; skip new orders.
        if dir_changed:
            if in_position:
                self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        if self._has_pending():
            return
        side = None
        if long_entry and not is_long:
            side = OrderSide.BUY
        elif short_entry and not is_short:
            side = OrderSide.SELL
        if side is None:
            return
        if in_position:
            # Close the opposite position first; open only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, close)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        self._ma_fast.update_raw(close)
        self._ma_medium.update_raw(close)
        self._ma_slow.update_raw(close)
        if not self._qqe.update(close):
            return None
        if not self._ma_fast.initialized or not self._ma_medium.initialized or not self._ma_slow.initialized:
            return None
        rs_index = self._qqe.rs_index
        if rs_index is None:
            return None
        ma_fast = float(self._ma_fast.value)
        ma_medium = float(self._ma_medium.value)
        ma_slow = float(self._ma_slow.value)
        self._medium_hist.append(ma_medium)
        lookback = int(self.config.direction_lookback)
        if len(self._medium_hist) >= lookback + 1:
            window = deque(list(self._medium_hist)[-(lookback + 1) :])
            if _rising(window):
                direction = 1
            elif _falling(window):
                direction = -1
            else:
                direction = 0
        else:
            direction = 0
        prev_direction = self._prev_direction
        self._prev_direction = direction
        self._direction = direction

        thresh = float(self.config.rsi_threshold)
        if rs_index > 50.0 + thresh:
            self._qqe_clong_streak = self._qqe_clong_streak + 1 if self._qqe_clong_streak else 1
        else:
            self._qqe_clong_streak = 0
        if rs_index < 50.0 - thresh:
            self._qqe_cshort_streak = self._qqe_cshort_streak + 1 if self._qqe_cshort_streak else 1
        else:
            self._qqe_cshort_streak = 0

        ma_ok_long = (
            not self.config.use_ma_filter
            or (close > ma_fast and ma_medium > ma_slow and ma_fast > ma_medium)
        )
        ma_ok_short = (
            not self.config.use_ma_filter
            or (close < ma_fast and ma_medium < ma_slow and ma_fast < ma_medium)
        )
        dir_ok_long = (
            not self.config.use_direction_filter or (direction > 0 and close > ma_slow)
        )
        dir_ok_short = (
            not self.config.use_direction_filter or (direction < 0 and close < ma_slow)
        )
        qqe_flong = ma_ok_long and dir_ok_long
        qqe_fshort = ma_ok_short and dir_ok_short

        if self._qqe_clong_streak > 0 and qqe_flong:
            self._buy_streak = self._buy_streak + 1 if self._buy_streak else 1
        else:
            self._buy_streak = 0
        if self._qqe_cshort_streak > 0 and qqe_fshort:
            self._sell_streak = self._sell_streak + 1 if self._sell_streak else 1
        else:
            self._sell_streak = 0

        if not trade:
            return None
        long_entry = self._buy_streak == 1
        short_entry = self._sell_streak == 1
        dir_changed = prev_direction is not None and direction != prev_direction
        return long_entry, dir_changed, short_entry, False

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

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        quantity = self._qty(price)
        if quantity is None:
            return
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
        self._qqe.reset()
        self._ma_fast.reset()
        self._ma_medium.reset()
        self._ma_slow.reset()
        self._medium_hist.clear()
        self._qqe_clong_streak = 0
        self._qqe_cshort_streak = 0
        self._buy_streak = 0
        self._sell_streak = 0
        self._direction = 0
        self._prev_direction = None
        self._exit_pending = False
        self._deferred_entry = None
