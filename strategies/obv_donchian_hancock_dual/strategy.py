from __future__ import annotations

import math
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
from nautilus_trader.indicators import ExponentialMovingAverage, SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "obv-donchian-hancock-dual"


class ObvDonchianHancockDualConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    use_volume_filter: bool = True
    vol_filter_length: PositiveInt = 20
    vol_filter_multiplier: PositiveFloat = 1.2
    use_oscillator: bool = True
    osc_length: PositiveInt = 40
    channel_slow_length: PositiveInt = 65
    channel_fast_percent: PositiveInt = 70
    trade_stop_pct: PositiveFloat = 7.5
    trade_trail_threshold_pct: PositiveFloat = 5.0
    trade_trail_min_pct: PositiveFloat = 5.0
    trade_leverage: PositiveInt = 2
    allow_long: bool = True
    allow_short: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class ObvDonchianHancockDual(Strategy):
    """Filtered OBV oscillator with dual Donchian price/OBV entries.

    FMZ index 3670 (Dual-directional-Trading-Strategy-Based-on-Quantitative-
    Indicators-Bullish-and-Bearish-Signals.md). Hancock filtered OBV oscillator
    plus slow/fast Donchian breakouts on price and OBV; flat-only entries,
    combined OBV+price exits, and leverage-scaled trail stops. Source period 1d.
    Managed ``order_fraction`` of initial capital replaces Pine equity-based sizing.
    Review 2026-08-17: price Donchian bottoms use ``low`` series (Pine ``lowest(low)``), not highs.

    Managed runtime contract: every opening goes through the shared capital-fraction
    decision with the Runtime exposure snapshot (``_qty``); entries stay flat-only. The
    source stop/trail from the actual average fill (``avg_px_open``) is kept as the loss
    exit; a hit cancels open orders and closes reduce-only, latching until actually flat
    with nothing pending. A net position without a strategy position record is closed
    through the same latch.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing and stop exit latch.
    """

    def __init__(self, config: ObvDonchianHancockDualConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if float(config.trade_stop_pct) / float(config.trade_leverage) >= 100.0:
            raise ValueError("trade_stop_pct / trade_leverage must be below 100")
        self.instrument: Instrument | None = None
        self._exit_pending = False
        self.signal_bar_type = config.bar_type
        slow = int(config.channel_slow_length)
        fast = slow * int(config.channel_fast_percent) // 100
        self._slow_len = slow
        self._fast_len = max(1, fast)
        self._highs: deque[float] = deque(maxlen=slow + 1)
        self._lows: deque[float] = deque(maxlen=slow + 1)
        self._obv_vals: deque[float] = deque(maxlen=slow + 1)
        self._closes: deque[float] = deque(maxlen=2)
        self._volumes: deque[float] = deque(maxlen=int(config.vol_filter_length))
        self._obv = 0.0
        self._obv_ema = ExponentialMovingAverage(int(config.osc_length))
        self._position_signal = 0
        self._prev_position_signal = 0
        self._long_high: float | None = None
        self._short_low: float | None = None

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
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        entry = self._avg_entry()

        if is_long:
            self._long_high = high if self._long_high is None else max(self._long_high, high)
        else:
            self._long_high = None
        if is_short:
            self._short_low = low if self._short_low is None else min(self._short_low, low)
        else:
            self._short_low = None

        stop_hit = False
        if is_long and entry is not None:
            stop_px = self._long_stop(entry, self._long_high)
            if stop_px is not None and low <= stop_px:
                stop_hit = True
        if is_short and entry is not None:
            stop_px = self._short_stop(entry, self._short_low)
            if stop_px is not None and high >= stop_px:
                stop_hit = True

        # Net position without a strategy position record: exit rather than hold unprotected.
        missing_record = (is_long or is_short) and entry is None
        if self._exit_pending or stop_hit or missing_record:
            if self._latch_exit(is_long or is_short):
                return
            is_long = False
            is_short = False
        if state is None:
            return

        if self._position_signal != self._prev_position_signal and (is_long or is_short):
            # The pending reduce-only close blocks entries on this bar (flat-only entries).
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return

        if self._has_pending():
            return

        flat = not is_long and not is_short
        if flat and self.config.allow_long and state["enter_long"]:
            self._enter(OrderSide.BUY, close)
        elif flat and self.config.allow_short and state["enter_short"]:
            self._enter(OrderSide.SELL, close)

    def _long_stop(self, entry: float, long_high: float | None) -> float | None:
        lev = float(self.config.trade_leverage)
        thresh_diff = (entry / lev) * (float(self.config.trade_trail_threshold_pct) / 100.0)
        trail_thresh = entry + thresh_diff
        stop_diff = (entry / lev) * (float(self.config.trade_stop_pct) / 100.0)
        if long_high is not None and long_high > trail_thresh:
            trail = long_high - (long_high / lev) * (float(self.config.trade_trail_min_pct) / 100.0)
            return trail
        return entry - stop_diff

    def _short_stop(self, entry: float, short_low: float | None) -> float | None:
        lev = float(self.config.trade_leverage)
        thresh_diff = (entry / lev) * (float(self.config.trade_trail_threshold_pct) / 100.0)
        trail_thresh = entry - thresh_diff
        stop_diff = (entry / lev) * (float(self.config.trade_stop_pct) / 100.0)
        if short_low is not None and short_low < trail_thresh:
            trail = short_low + (short_low / lev) * (float(self.config.trade_trail_min_pct) / 100.0)
            return trail
        return entry + stop_diff

    def _advance(self, bar: Bar, *, trade: bool) -> dict | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        self._highs.append(high)
        self._lows.append(low)
        self._volumes.append(volume)
        prev_close = self._closes[-1] if self._closes else close
        self._closes.append(close)
        if len(self._volumes) < int(self.config.vol_filter_length):
            return None
        vols = list(self._volumes)
        avg_vol = sum(vols) / len(vols)
        variance = sum((v - avg_vol) ** 2 for v in vols) / len(vols)
        stdev = math.sqrt(variance)
        threshold = abs(avg_vol - stdev * float(self.config.vol_filter_multiplier))
        if self.config.use_volume_filter and volume < threshold:
            obv_raw = self._obv
        else:
            change = close - prev_close
            sign = 1.0 if change > 0 else (-1.0 if change < 0 else 0.0)
            obv_raw = self._obv + sign * volume
        self._obv = obv_raw
        if self.config.use_oscillator:
            self._obv_ema.update_raw(obv_raw)
            if not self._obv_ema.initialized:
                return None
            obv = obv_raw - float(self._obv_ema.value)
        else:
            obv = obv_raw
        self._obv_vals.append(obv)
        if len(self._highs) < self._slow_len + 1:
            return None

        highs = list(self._highs)
        lows = list(self._lows)
        obvs = list(self._obv_vals)

        def donchian_top(vals: list[float], length: int, offset: int = 0) -> float:
            if offset:
                window = vals[-(length + offset) : -offset]
            else:
                window = vals[-length:]
            return max(window)

        def donchian_bot(vals: list[float], length: int, offset: int = 0) -> float:
            if offset:
                window = vals[-(length + offset) : -offset]
            else:
                window = vals[-length:]
            return min(window)

        slow_top_p = donchian_top(highs, self._slow_len, offset=1)
        slow_bot_p = donchian_bot(lows, self._slow_len, offset=1)
        fast_top_p = donchian_top(highs, self._fast_len, offset=1)
        fast_bot_p = donchian_bot(lows, self._fast_len, offset=1)
        slow_top_o = donchian_top(obvs, self._slow_len, offset=1)
        slow_bot_o = donchian_bot(obvs, self._slow_len, offset=1)
        fast_top_o = donchian_top(obvs, self._fast_len, offset=1)
        fast_bot_o = donchian_bot(obvs, self._fast_len, offset=1)

        enter_long_price = high > slow_top_p
        exit_long_price = low < fast_bot_p
        enter_short_price = low < slow_bot_p
        exit_short_price = high > fast_top_p
        enter_long_obv = obv > slow_top_o and (not self.config.use_oscillator or obv > 0.0)
        enter_short_obv = obv < fast_bot_o and (not self.config.use_oscillator or obv < 0.0)
        exit_long_obv = obv < slow_bot_o
        exit_short_obv = obv > fast_top_o

        enter_long = enter_long_obv and enter_long_price
        enter_short = enter_short_obv and enter_short_price
        exit_long = exit_long_obv and exit_long_price
        exit_short = exit_short_obv and exit_short_price

        self._prev_position_signal = self._position_signal
        if enter_long:
            self._position_signal = 1
        elif enter_short:
            self._position_signal = -1
        elif exit_long or exit_short:
            self._position_signal = 0

        if not trade:
            return None
        return {
            "enter_long": enter_long,
            "enter_short": enter_short,
            "exit_long": exit_long,
            "exit_short": exit_short,
        }

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress.
        """
        self._exit_pending = True
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id,
            strategy_id=self.id,
        )
        if not positions:
            return None
        return float(positions[0].avg_px_open)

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
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._highs.clear()
        self._lows.clear()
        self._obv_vals.clear()
        self._closes.clear()
        self._volumes.clear()
        self._obv = 0.0
        self._obv_ema.reset()
        self._position_signal = 0
        self._prev_position_signal = 0
        self._long_high = None
        self._short_low = None
        self._exit_pending = False
