from __future__ import annotations

from datetime import datetime, timedelta, timezone

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import OrderSizingError
from algorover_backtest_core.order_sizing import capital_fraction_decision
from algorover_backtest_core.order_sizing import round_order_quantity
from algorover_backtest_core.order_sizing import validate_order_minimums
from algorover_backtest_core.runtime_events import emit_order_sizing_approved
from algorover_backtest_core.runtime_events import emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import MovingAverageType, RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "rsi-vwap-rejection-trail-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self._length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    def update(self, high: float, low: float, close: float) -> float | None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self._length:
                return None
            self.value = sum(self._pending) / self._length
            return self.value
        self.value = ((self._length - 1) * self.value + tr) / self._length
        return self.value


class RsiVwapRejectionTrailFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    rsi_length: PositiveInt = 14
    rsi_overbought: PositiveFloat = 72.0
    rsi_oversold: PositiveFloat = 28.0
    min_volume: PositiveFloat = 500.0
    cooldown_bars: PositiveInt = 10
    atr_length: PositiveInt = 14
    atr_multiplier: PositiveFloat = 1.5
    use_trailing: bool = True
    trailing_pct: PositiveFloat = 1.5
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class RsiVwapRejectionTrailFlip(Strategy):
    """RSI cross with VWAP rejection filter and trailing or ATR exits.

    FMZ index 4266 (Multi-Indicator-Dynamic-Reversal-Trading-System-RSI-and-VWAP-Synergistic-Reversal-Strategy.md).
    Short on RSI crossing below overbought with volume filter, bearish rejection
    (close below prior close but above session VWAP) and cooldown; long mirrored on
    oversold cross with bullish rejection. Default trailing stop 1.5% of price;
    optional symmetric ATR bracket when trailing disabled. Source 1h bars.
    Review 2026-08-19: session VWAP uses hlc3 per Pine ``ta.vwap(hlc3)``.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing (``order_fraction``) replaces
    the balance-based ``notional_fraction``; reversals close reduce-only first and open only
    once flat; the source trailing stop (or ATR bracket) is rebuilt from the average fill
    after a restart and latches reduce-only closes until flat.
    """

    def __init__(self, config: RsiVwapRejectionTrailFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("single-position exposure envelope must not exceed 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.trailing_pct < 100.0:
            raise ValueError("trailing_pct must be in [0.1, 100)")
        self._exit_pending = False
        self._pending_entry_side: OrderSide | None = None
        self._pending_entry_price = 0.0
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._rsi = RelativeStrengthIndex(int(config.rsi_length), ma_type=MovingAverageType.WILDER)
        self._atr = _WilderAtr(int(config.atr_length))
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._prev_close: float | None = None
        self._prev_rsi: float | None = None
        self._bar_index = 0
        self._last_long_bar = -10_000
        self._last_short_bar = -10_000
        self._trail_stop = 0.0
        self._trail_offset = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        side = self._side()
        exit_now = self._exit_pending or (side != 0 and self._exit_hit(side, high=high, low=low))
        signals = self._advance(bar, trade=True)
        # Risk exit runs before indicator readiness and pending-order checks.
        if exit_now:
            self._latch_exit(side)
            return
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        if long_sig and side != 1:
            self._last_long_bar = self._bar_index
            self._reverse_to(OrderSide.BUY, side, close)
        elif short_sig and side != -1:
            self._last_short_bar = self._bar_index
            self._reverse_to(OrderSide.SELL, side, close)

    def _side(self) -> int:
        if self.portfolio.is_net_long(self.config.instrument_id):
            return 1
        if self.portfolio.is_net_short(self.config.instrument_id):
            return -1
        return 0

    def _exit_hit(self, side: int, *, high: float, low: float) -> bool:
        """Source trailing stop or ATR bracket; rebuilt from the average fill after restart."""
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            # A net position without a strategy position record is closed, never held.
            return True
        long = side > 0
        if self.config.use_trailing:
            if self._trail_offset <= 0.0:
                entry = float(positions[0].avg_px_open)
                if entry <= 0.0:
                    return True
                self._arm_exits(entry, long=long)
            if long:
                self._trail_peak = max(self._trail_peak, high)
                return low <= self._trail_peak - self._trail_offset
            self._trail_floor = min(self._trail_floor, low)
            return high >= self._trail_floor + self._trail_offset
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            entry = float(positions[0].avg_px_open)
            if entry <= 0.0 or self._atr.value is None:
                return True
            self._arm_exits(entry, long=long)
        return self._bracket_hit(long=long, high=high, low=low)

    def _latch_exit(self, side: int) -> None:
        """Cancel orders and keep closing until actually flat with nothing pending."""
        self._exit_pending = True
        self._pending_entry_side = None
        self._clear_exits()
        self.cancel_all_orders(self.config.instrument_id)
        if side != 0:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _reverse_to(self, order_side: OrderSide, side: int, price: float) -> None:
        """Close-then-open: the replacement is sized only once the account is flat."""
        if side != 0:
            self._pending_entry_side = order_side
            self._pending_entry_price = price
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._pending_entry_side = None
        self._enter(order_side, price)

    def on_position_closed(self, event) -> None:
        order_side = self._pending_entry_side
        if order_side is None or self._exit_pending:
            return
        if self._side() != 0 or self._has_pending():
            return
        self._pending_entry_side = None
        self._enter(order_side, self._pending_entry_price)

    def _arm_exits(self, close: float, *, long: bool) -> None:
        if self.config.use_trailing:
            offset = close * float(self.config.trailing_pct) * 0.01
            self._trail_offset = offset
            if long:
                self._trail_peak = close
                self._trail_floor = 0.0
            else:
                self._trail_floor = close
                self._trail_peak = 0.0
        else:
            atr_val = self._atr.value
            if atr_val is None:
                return
            dist = float(self.config.atr_multiplier) * atr_val
            if long:
                self._stop_price = close - dist
                self._take_profit_price = close + dist
            else:
                self._stop_price = close + dist
                self._take_profit_price = close - dist

    def _clear_exits(self) -> None:
        self._trail_stop = 0.0
        self._trail_offset = 0.0
        self._trail_peak = 0.0
        self._trail_floor = 0.0
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _session_vwap(
        self,
        bar: Bar,
        high: float,
        low: float,
        close: float,
        volume: float,
    ) -> float:
        session_date = datetime.fromtimestamp(
            bar.ts_event / 1_000_000_000,
            timezone.utc,
        ).date()
        if session_date != self._session_date:
            self._session_date = session_date
            self._session_pv = 0.0
            self._session_volume = 0.0
        typical = (high + low + close) / 3.0
        self._session_pv += typical * volume
        self._session_volume += volume
        if self._session_volume > 0.0:
            return self._session_pv / self._session_volume
        return close

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        volume = bar.volume.as_double()
        vwap = self._session_vwap(bar, high, low, close, volume)
        self._rsi.update_raw(close)
        self._atr.update(high, low, close)
        if not self._rsi.initialized or self._prev_close is None or self._prev_rsi is None:
            if self._rsi.initialized:
                self._prev_rsi = float(self._rsi.value) * 100.0
            self._prev_close = close
            self._bar_index += 1
            return None
        rsi_val = float(self._rsi.value) * 100.0
        prev_rsi = self._prev_rsi
        prev_close = self._prev_close
        ob = float(self.config.rsi_overbought)
        os_level = float(self.config.rsi_oversold)
        bearish_rejection = close < prev_close and close > vwap
        bullish_rejection = close > prev_close and close < vwap
        can_short = (self._bar_index - self._last_short_bar) > int(self.config.cooldown_bars)
        can_long = (self._bar_index - self._last_long_bar) > int(self.config.cooldown_bars)
        vol_ok = volume > float(self.config.min_volume)
        rsi_cross_under_ob = prev_rsi >= ob and rsi_val < ob
        rsi_cross_over_os = prev_rsi <= os_level and rsi_val > os_level
        long_sig = rsi_cross_over_os and vol_ok and bullish_rejection and can_long
        short_sig = rsi_cross_under_ob and vol_ok and bearish_rejection and can_short
        self._prev_rsi = rsi_val
        self._prev_close = close
        self._bar_index += 1
        if not trade:
            return long_sig, short_sig
        return long_sig, short_sig

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        # Source arms the exits from the signal close when it submits the entry.
        self._clear_exits()
        self._arm_exits(price, long=side == OrderSide.BUY)
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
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
        self._pending_entry_side = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._rsi.reset()
        self._session_date = None
        self._session_pv = 0.0
        self._session_volume = 0.0
        self._prev_close = None
        self._prev_rsi = None
        self._bar_index = 0
        self._last_long_bar = -10_000
        self._last_short_bar = -10_000
        self._clear_exits()
        self._exit_pending = False
        self._pending_entry_side = None
