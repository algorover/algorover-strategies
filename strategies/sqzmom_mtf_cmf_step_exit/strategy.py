from __future__ import annotations

from collections import deque
from datetime import timedelta

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "sqzmom-mtf-cmf-step-exit"


def _derive_bar_type(instrument_id: InstrumentId, spec: str) -> BarType:
    return BarType.from_str(f"{instrument_id}-{spec}")


def linear_regression_last(values: list[float]) -> float:
    count = len(values)
    mean_x = (count - 1) / 2.0
    offset = values[0]
    deviations = [value - offset for value in values]
    mean_deviation = sum(deviations) / count
    covariance = sum(
        (index - mean_x) * (deviation - mean_deviation)
        for index, deviation in enumerate(deviations)
    )
    variance = sum((index - mean_x) ** 2 for index in range(count))
    slope = covariance / variance
    fitted = mean_deviation + slope * ((count - 1) - mean_x)
    return offset + fitted


def money_flow_min_pattern(history: deque[float]) -> bool:
    if len(history) < 5:
        return False
    mf4, mf3, mf2, mf1, mf0 = history[0], history[1], history[2], history[3], history[4]
    return mf4 > mf3 and mf3 > mf2 and mf2 < mf1 and mf1 < mf0


def money_flow_max_pattern(history: deque[float]) -> bool:
    if len(history) < 5:
        return False
    mf4, mf3, mf2, mf1, mf0 = history[0], history[1], history[2], history[3], history[4]
    return mf4 < mf3 and mf3 < mf2 and mf2 > mf1 and mf1 > mf0


class _SqmTracker:
    def __init__(self, length: int) -> None:
        self.length = length
        self._highs: deque[float] = deque(maxlen=length)
        self._lows: deque[float] = deque(maxlen=length)
        self._closes: deque[float] = deque(maxlen=length)
        self._raws: deque[float] = deque(maxlen=length)
        self.value: float | None = None
        self._prev_value: float | None = None

    def update(self, high: float, low: float, close: float) -> float | None:
        self._highs.append(high)
        self._lows.append(low)
        self._closes.append(close)
        if len(self._highs) < self.length:
            return None
        hh = max(self._highs)
        ll = min(self._lows)
        mid = (hh + ll) / 2.0
        basis = sum(self._closes) / self.length
        raw = close - (mid + basis) / 2.0
        self._raws.append(raw)
        if len(self._raws) < self.length:
            return None
        val = linear_regression_last(list(self._raws))
        self._prev_value = self.value
        self.value = val
        return val

    def rising(self) -> bool:
        return (
            self.value is not None
            and self._prev_value is not None
            and self.value > self._prev_value
        )

    def falling(self) -> bool:
        return (
            self.value is not None
            and self._prev_value is not None
            and self.value < self._prev_value
        )

    def reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._closes.clear()
        self._raws.clear()
        self.value = None
        self._prev_value = None


class _CmfTracker:
    def __init__(self, length: int) -> None:
        self.length = length
        self._ads: deque[float] = deque(maxlen=length)
        self._vols: deque[float] = deque(maxlen=length)
        self._mf_history: deque[float] = deque(maxlen=5)
        self._min_flags: deque[bool] = deque(maxlen=4)
        self._max_flags: deque[bool] = deque(maxlen=4)
        self.value: float | None = None

    def update(self, high: float, low: float, close: float, volume: float) -> float | None:
        if (close == high and close == low) or high == low:
            ad = 0.0
        else:
            ad = ((2.0 * close - low - high) / (high - low)) * volume
        self._ads.append(ad)
        self._vols.append(volume)
        if len(self._ads) < self.length:
            return None
        mf = sum(self._ads) / sum(self._vols)
        self._mf_history.append(mf)
        self.value = mf
        min_flag = money_flow_min_pattern(self._mf_history)
        max_flag = money_flow_max_pattern(self._mf_history)
        self._min_flags.append(min_flag)
        self._max_flags.append(max_flag)
        return mf

    def recent_min(self) -> bool:
        return any(self._min_flags)

    def recent_max(self) -> bool:
        return any(self._max_flags)

    def reset(self) -> None:
        self._ads.clear()
        self._vols.clear()
        self._mf_history.clear()
        self._min_flags.clear()
        self._max_flags.clear()
        self.value = None


class SqzmomMtfCmfStepExitConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    lower_bar_spec: str = "30-MINUTE-LAST-EXTERNAL"
    sqm_length: PositiveInt = 20
    kauf_period: PositiveInt = 20
    kauf_mult: PositiveFloat = 2.0
    min_profit_sl_pct: PositiveFloat = 5.0
    longest_sl_pct: PositiveFloat = 10.0
    sl_step_factor: PositiveFloat = 0.5
    cmf_length: PositiveInt = 11
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class SqzmomMtfCmfStepExit(Strategy):
    """Multi-timeframe squeeze momentum with CMF filter and stepped exits.

    FMZ index 3169 — Adaptive-Take-Profit-and-Stop-Loss-Strategy-Based-on-Dual-Time-Frames-and-Momentum-Indicators.md.
    Executable Pine on ``period: 15m``: main SQM rising/falling with CMF dip pattern and
    ``lowest(sqm,5)<0`` / ``highest>0``; lower TF SQM (30m for 15m chart) confirms direction.
    Progressive take-profit ratchets stop from entry average. Kauffman ``sma(h-l)*mult`` trail
    seeds flat stops. Higher TF (5m) SQM and EMA filters are commented out in Pine. Bar TF:
    source ``15m`` → ``15-MINUTE-LAST-EXTERNAL`` plus native ``30-MINUTE`` feed.
    Managed ``order_fraction`` sizing replaces Pine percent-of-equity sizing.

    Changelog:
    2026-08-13: Ratchet stepped stops before intrabar stop hit (Pine updates
    ``stop_condition_*`` then ``strategy.exit`` on the same bar).

    Strategy Refactor V3 (2026-09-26): opening orders go only through the shared managed
    capital-fraction decision with the Runtime exposure snapshot (the source
    account-balance ``notional_fraction`` 0.3 maps to ``leverage x order_fraction``). A
    reversal closes reduce-only first and opens the new side only in
    ``on_position_closed`` once the account is flat with no pending orders. The source
    stop (``longest_sl_pct`` from the entry signal close, Kauffman seed, profit ratchet)
    is unchanged; after a restart without stop state it is rebuilt from the actual
    average fill (``avg_px_open``), a position without a strategy position record is
    closed, and every stop exit cancels orders and latches reduce-only closes until flat
    with nothing pending.
    """

    def __init__(self, config: SqzmomMtfCmfStepExitConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds max_total_exposure_fraction")
        if not 0.1 <= config.longest_sl_pct <= 99.99:
            raise ValueError("longest_sl_pct must be between 0.1 and 99.99")
        if not 0.1 <= config.min_profit_sl_pct <= 99.99:
            raise ValueError("min_profit_sl_pct must be between 0.1 and 99.99")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None
        self.lower_bar_type = _derive_bar_type(config.instrument_id, config.lower_bar_spec)
        sqm_len = int(config.sqm_length)
        self._main_sqm = _SqmTracker(sqm_len)
        self._lower_sqm = _SqmTracker(sqm_len)
        self._cmf = _CmfTracker(int(config.cmf_length))
        self._hl_range = SimpleMovingAverage(int(config.kauf_period))
        self._sqm_history: deque[float] = deque(maxlen=5)
        self._current_target_price = 0.0
        self._current_sl_price = 0.0
        self._current_target_per = 0.0
        self._current_profit_per = 0.0
        self._stop_condition_long = 0.0
        self._stop_condition_short = 99999999.9

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.request_bars(self.lower_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)
        self.subscribe_bars(self.lower_bar_type)

    def on_historical_data(self, data) -> None:
        if not isinstance(data, Bar):
            return
        if data.bar_type == self.signal_bar_type:
            self._advance_main(data, trade=False)
        elif data.bar_type == self.lower_bar_type:
            self._advance_lower(data)

    def on_bar(self, bar: Bar) -> None:
        if self.instrument is None:
            return
        if bar.bar_type == self.lower_bar_type:
            self._advance_lower(bar)
            return
        if bar.bar_type != self.signal_bar_type:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        iid = self.config.instrument_id
        is_long = self.portfolio.is_net_long(iid)
        is_short = self.portfolio.is_net_short(iid)
        in_position = is_long or is_short
        hl_diff = self._update_hl_range(high, low)
        self._advance_main(bar, trade=False)

        missing_record = False
        if in_position and self._current_sl_price == 0.0 and not self._exit_pending:
            # Restart without stop state: rebuild the source stop from the actual fill.
            entry = self._entry_avg_price()
            if entry is None or entry <= 0.0:
                missing_record = True
            else:
                self._arm_targets(entry, is_long=is_long)
        if is_long:
            self._update_long_stops(close)
        elif is_short:
            self._update_short_stops(close)
        else:
            if hl_diff is not None:
                self._stop_condition_long = low - hl_diff * float(self.config.kauf_mult)
                self._stop_condition_short = high + hl_diff * float(self.config.kauf_mult)

        stop_hit = missing_record or (
            is_long and self._stop_condition_long > 0.0 and low <= self._stop_condition_long
        ) or (
            is_short and self._stop_condition_short < 99999999.0 and high >= self._stop_condition_short
        )
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._reset_position_state()
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False

        enter_long, enter_short = self._entry_signals()
        side = None
        if enter_long and not is_long:
            side = OrderSide.BUY
        elif enter_short and not is_short:
            side = OrderSide.SELL
        if side is None or self._has_pending():
            return
        if in_position:
            # Close reduce-only first; the new side opens only once actually flat.
            self._deferred_entry = (side, close)
            self.close_all_positions(iid, reduce_only=True)
            return
        self._enter(side, close)

    def _advance_main(self, bar: Bar, trade: bool) -> None:
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        volume = bar.volume.as_double()
        self._cmf.update(high, low, close, volume)
        val = self._main_sqm.update(high, low, close)
        if val is not None:
            self._sqm_history.append(val)

    def _advance_lower(self, bar: Bar) -> None:
        self._lower_sqm.update(
            bar.high.as_double(),
            bar.low.as_double(),
            bar.close.as_double(),
        )

    def _update_hl_range(self, high: float, low: float) -> float | None:
        self._hl_range.update_raw(high - low)
        if not self._hl_range.initialized:
            return None
        return float(self._hl_range.value)

    def _entry_signals(self) -> tuple[bool, bool]:
        if self._main_sqm.value is None or self._lower_sqm.value is None:
            return False, False
        low_long = self._lower_sqm.rising()
        low_short = self._lower_sqm.falling()
        main_rising = self._main_sqm.rising()
        main_falling = self._main_sqm.falling()
        lowest_neg = len(self._sqm_history) == 5 and min(self._sqm_history) < 0.0
        highest_pos = len(self._sqm_history) == 5 and max(self._sqm_history) > 0.0
        cond_long = main_rising and self._cmf.recent_min() and lowest_neg
        cond_short = main_falling and self._cmf.recent_max() and highest_pos
        return low_long and cond_long, low_short and cond_short

    def _arm_targets(self, close: float, *, is_long: bool) -> None:
        min_pct = float(self.config.min_profit_sl_pct) / 100.0
        longest = float(self.config.longest_sl_pct) / 100.0
        self._current_target_per = min_pct
        self._current_profit_per = 0.0
        if is_long:
            self._current_target_price = close * (1.0 + min_pct)
            self._current_sl_price = close * (1.0 - longest)
        else:
            self._current_target_price = close * (1.0 - min_pct)
            self._current_sl_price = close * (1.0 + longest)

    def _update_long_stops(self, close: float) -> None:
        if close > self._current_target_price:
            self._ratchet_targets(is_long=True)
        self._stop_condition_long = max(self._stop_condition_long, self._current_sl_price)

    def _update_short_stops(self, close: float) -> None:
        if close < self._current_target_price:
            self._ratchet_targets(is_long=False)
        self._stop_condition_short = min(self._stop_condition_short, self._current_sl_price)

    def _ratchet_targets(self, *, is_long: bool) -> None:
        entry_px = self._entry_avg_price()
        if entry_px is None:
            return
        min_profit = float(self.config.min_profit_sl_pct)
        sl_step = float(self.config.sl_step_factor)
        if self._current_profit_per == 0.0:
            profit_per = (min_profit * sl_step) / 100.0
        else:
            profit_per = self._current_profit_per + (min_profit * sl_step) / 100.0
        target_per = self._current_target_per + min_profit / 100.0
        if is_long:
            self._current_target_price = entry_px * (1.0 + target_per)
            self._current_sl_price = entry_px * (1.0 + profit_per)
        else:
            self._current_target_price = entry_px * (1.0 - target_per)
            self._current_sl_price = entry_px * (1.0 - profit_per)
        self._current_profit_per = profit_per
        self._current_target_per = target_per

    def _entry_avg_price(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

    def _reset_position_state(self) -> None:
        self._current_target_price = 0.0
        self._current_sl_price = 0.0
        self._current_target_per = 0.0
        self._current_profit_per = 0.0
        self._stop_condition_long = 0.0
        self._stop_condition_short = 99999999.9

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

    def _is_flat(self) -> bool:
        return not self.cache.positions_open(instrument_id=self.config.instrument_id)

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        # Source strategy.entry arms the targets from the signal close.
        self._arm_targets(price, is_long=side == OrderSide.BUY)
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

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)
        self.unsubscribe_bars(self.lower_bar_type)

    def on_reset(self) -> None:
        self._main_sqm.reset()
        self._lower_sqm.reset()
        self._cmf.reset()
        self._hl_range.reset()
        self._sqm_history.clear()
        self._reset_position_state()
        self._exit_pending = False
        self._deferred_entry = None
