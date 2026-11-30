from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import (
    emit_order_sizing_approved, emit_order_sizing_rejection,
)
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


STRATEGY_SLUG = "ema-breakout-dca-tiered-tp-flip"
# Source 1-2-6 leg weights in units of order_fraction (9 units per full cycle).
DCA_LEG_UNITS = (1.0, 2.0, 6.0)


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


def _reduction_order(net_position: object, fraction: float) -> tuple[OrderSide, float] | None:
    signed_quantity = float(net_position)
    if signed_quantity == 0.0:
        return None
    side = OrderSide.SELL if signed_quantity > 0.0 else OrderSide.BUY
    return side, abs(signed_quantity) * fraction


class EmaBreakoutDcaTieredTpFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_length: PositiveInt = 48
    rsi_length: PositiveInt = 14
    macd_short_length: PositiveInt = 12
    macd_long_length: PositiveInt = 30
    macd_signal_length: PositiveInt = 9
    bb_length: PositiveInt = 20
    bb_mult: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 1.5
    fixed_sl_pct: PositiveFloat = 1.3
    take_profit_pct_1: PositiveFloat = 0.5
    take_profit_pct_2: PositiveFloat = 1.0
    dca_level_1_pct: PositiveFloat = 1.0
    dca_level_2_pct: PositiveFloat = 2.0
    enable_dca: bool = True
    use_htf_confirmation: bool = True
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.0333333333
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaBreakoutDcaTieredTpFlip(Strategy):
    """EMA breakout with RSI/MACD/BB confirm, 1-2-6 DCA, and tiered take-profit.

    FMZ index 3945 (Multi-Indicator-Confirmation-EMA-Breakout-with-DCA-and-Dynamic-Take-Profit-Strategy.md).
    Long on EMA cross up with RSI>60, MACD bullish, near prior low, bullish RSI divergence,
  optional HTF second pivot low; alternate BB crossunder/crossover with RSI extremes. DCA at
  1%/2% adverse moves; partial TP at 0.5%/1%; percent stop with breakeven after second TP.
  Source 1d.
  Review 2026-08-18: fix BB cross direction (crossunder lower / crossover upper).
  notional_fraction replaces Pine equity sizing (1-2-6 legs).

    Sizing (Strategy Refactor V3): ``order_fraction`` is one DCA unit of
    ``initial_capital x leverage``; the entry, first and second DCA legs use
    ``strategy_size_multiplier`` 1, 2 and 6 through the shared managed decision
    with the Runtime exposure snapshot (current gross plus reserved opening
    orders). At most one opening order per bar and none while any order is
    pending; ``order_fraction x 9 <= max_total_exposure_fraction`` is validated at
    construction. Take-profits reduce a fraction of the actual net position
    reduce-only. The percent stop cancels open orders and latches reduce-only
    closes until flat with nothing pending. A signal against an open position
    closes it reduce-only first and opens the new side only in
    ``on_position_closed`` once flat with nothing pending. After a restart with
    an open position and no stop state, entry/stop/take-profits are rebuilt from
    ``avg_px_open`` and further DCA legs are disabled for that position.

    Changelog 2026-09-26: V3 managed sizing replaces balance x notional_fraction x
    1/9, 2/9, 6/9; close-then-open reversal, exit latch, restart stop rebuild.
    """

    def __init__(self, config: EmaBreakoutDcaTieredTpFlipConfig) -> None:
        super().__init__(config)
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.order_fraction * sum(DCA_LEG_UNITS) > config.max_total_exposure_fraction:
            raise ValueError("order_fraction x 9 DCA units exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100 or not 0.1 <= config.fixed_sl_pct < 100:
            raise ValueError("stop_loss_pct and fixed_sl_pct must be at least 0.1 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema = ExponentialMovingAverage(int(config.ema_length))
        self._macd_fast = ExponentialMovingAverage(int(config.macd_short_length))
        self._macd_slow = ExponentialMovingAverage(int(config.macd_long_length))
        self._macd_signal = ExponentialMovingAverage(int(config.macd_signal_length))
        self._closes: deque[float] = deque(maxlen=int(config.bb_length))
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev: float | None = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._price_highs: deque[float] = deque(maxlen=5)
        self._price_lows: deque[float] = deque(maxlen=5)
        self._rsi_highs: deque[float] = deque(maxlen=5)
        self._rsi_lows: deque[float] = deque(maxlen=5)
        self._high_hist: deque[float] = deque(maxlen=5)
        self._low_hist: deque[float] = deque(maxlen=5)
        self._htf_pivot_low_count = 0
        self._htf_pivot_high_count = 0
        self._bar_idx = 0
        self._long_entry = 0.0
        self._short_entry = 0.0
        self._long_dca = 0
        self._short_dca = 0
        self._vol_stop = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._tp1_hit = False
        self._tp2_hit = False
        self._prev_close: float | None = None
        self._prev_ema: float | None = None
        self._prev_upper: float | None = None
        self._prev_lower: float | None = None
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
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        self._bar_idx += 1
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        stop_hit = False
        if (is_long or is_short) and not self._exit_pending:
            self._rebuild_trade_state(is_long=is_long)
            stop_hit = self._manage_exits(
                high=high, low=low, close=close, is_long=is_long, is_short=is_short,
            )

        signals = self._advance(bar, trade=True)
        if self._exit_pending or stop_hit:
            if stop_hit:
                self._reset_trade()
            in_position = self.portfolio.is_net_long(trade_id) or self.portfolio.is_net_short(trade_id)
            if self._latch_exit(in_position):
                return
        if signals is None or self._has_pending():
            return
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        long_sig, short_sig = signals
        if long_sig:
            if is_short:
                self._close_then_open(OrderSide.BUY, close)
                return
            if not is_long:
                self._open_long(close)
        elif short_sig:
            if is_long:
                self._close_then_open(OrderSide.SELL, close)
                return
            if not is_short:
                self._open_short(close)

        if self.config.enable_dca:
            self._maybe_dca(high=high, low=low, close=close)

    def _close_then_open(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once actually flat."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id:
            return
        self._reset_trade()
        if self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        if (
            self._exit_pending
            or self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self._has_pending()
        ):
            return
        if side == OrderSide.BUY:
            self._open_long(price)
        else:
            self._open_short(price)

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

    def _rebuild_trade_state(self, *, is_long: bool) -> None:
        """Restart with an open position and no stop state: rebuild from avg_px_open."""
        if self._vol_stop > 0.0:
            return
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        avg = float(positions[0].avg_px_open) if positions else 0.0
        if avg <= 0.0:
            # No usable average entry: fall back to the exit latch.
            self._exit_pending = True
            return
        sl = float(self.config.stop_loss_pct) / 100.0
        tp1 = float(self.config.take_profit_pct_1) / 100.0
        tp2 = float(self.config.take_profit_pct_2) / 100.0
        self._tp1_hit = False
        self._tp2_hit = False
        if is_long:
            self._long_entry, self._short_entry = avg, 0.0
            self._long_dca, self._short_dca = 2, 0
            self._vol_stop = avg * (1.0 - sl)
            self._tp1, self._tp2 = avg * (1.0 + tp1), avg * (1.0 + tp2)
        else:
            self._short_entry, self._long_entry = avg, 0.0
            self._short_dca, self._long_dca = 2, 0
            self._vol_stop = avg * (1.0 + sl)
            self._tp1, self._tp2 = avg * (1.0 - tp1), avg * (1.0 - tp2)

    def _open_long(self, close: float) -> None:
        self._long_entry = close
        self._short_entry = 0.0
        self._long_dca = 0
        self._short_dca = 0
        self._tp1_hit = False
        self._tp2_hit = False
        sl = float(self.config.stop_loss_pct) / 100.0
        self._vol_stop = close * (1.0 - sl)
        tp1 = float(self.config.take_profit_pct_1) / 100.0
        tp2 = float(self.config.take_profit_pct_2) / 100.0
        self._tp1 = close * (1.0 + tp1)
        self._tp2 = close * (1.0 + tp2)
        self._enter_fraction(OrderSide.BUY, close, DCA_LEG_UNITS[0])

    def _open_short(self, close: float) -> None:
        self._short_entry = close
        self._long_entry = 0.0
        self._long_dca = 0
        self._short_dca = 0
        self._tp1_hit = False
        self._tp2_hit = False
        sl = float(self.config.stop_loss_pct) / 100.0
        self._vol_stop = close * (1.0 + sl)
        tp1 = float(self.config.take_profit_pct_1) / 100.0
        tp2 = float(self.config.take_profit_pct_2) / 100.0
        self._tp1 = close * (1.0 - tp1)
        self._tp2 = close * (1.0 - tp2)
        self._enter_fraction(OrderSide.SELL, close, DCA_LEG_UNITS[0])

    def _maybe_dca(self, *, high: float, low: float, close: float) -> None:
        trade_id = self.config.instrument_id
        d1 = float(self.config.dca_level_1_pct) / 100.0
        d2 = float(self.config.dca_level_2_pct) / 100.0
        fixed = float(self.config.fixed_sl_pct) / 100.0
        if self.portfolio.is_net_long(trade_id) and self._long_entry > 0.0:
            if self._long_dca == 0 and close < self._long_entry * (1.0 - d1):
                self._long_dca = 1
                self._enter_fraction(OrderSide.BUY, close, DCA_LEG_UNITS[1])
            elif self._long_dca == 1 and close < self._long_entry * (1.0 - d2):
                self._long_dca = 2
                self._vol_stop = self._long_entry * (1.0 - fixed)
                self._enter_fraction(OrderSide.BUY, close, DCA_LEG_UNITS[2])
        elif self.portfolio.is_net_short(trade_id) and self._short_entry > 0.0:
            if self._short_dca == 0 and close > self._short_entry * (1.0 + d1):
                self._short_dca = 1
                self._enter_fraction(OrderSide.SELL, close, DCA_LEG_UNITS[1])
            elif self._short_dca == 1 and close > self._short_entry * (1.0 + d2):
                self._short_dca = 2
                self._vol_stop = self._short_entry * (1.0 + fixed)
                self._enter_fraction(OrderSide.SELL, close, DCA_LEG_UNITS[2])

    def _manage_exits(
        self,
        *,
        high: float,
        low: float,
        close: float,
        is_long: bool,
        is_short: bool,
    ) -> bool:
        """Process tiered take-profits; return True when the percent stop is breached."""
        if is_long:
            if not self._tp1_hit and self._tp1 > 0.0 and high >= self._tp1:
                self._tp1_hit = True
                self._reduce_fraction(0.25)
            if not self._tp2_hit and self._tp2 > 0.0 and high >= self._tp2:
                self._tp2_hit = True
                self._vol_stop = self._long_entry
                self._reduce_fraction(0.50)
            if self._vol_stop > 0.0 and low <= self._vol_stop:
                return True
        elif is_short:
            if not self._tp1_hit and self._tp1 > 0.0 and low <= self._tp1:
                self._tp1_hit = True
                self._reduce_fraction(0.25)
            if not self._tp2_hit and self._tp2 > 0.0 and low <= self._tp2:
                self._tp2_hit = True
                self._vol_stop = self._short_entry
                self._reduce_fraction(0.50)
            if self._vol_stop > 0.0 and high >= self._vol_stop:
                return True
        return False

    def _reduce_fraction(self, fraction: float) -> None:
        trade_id = self.config.instrument_id
        reduction = _reduction_order(self.portfolio.net_position(trade_id), fraction)
        if reduction is None or self.instrument is None:
            return
        side, qty = reduction
        if qty <= 0.0:
            return
        try:
            reduce_qty = self.instrument.make_qty(qty, round_down=True)
        except (ValueError, AttributeError):
            return
        if reduce_qty.as_double() <= 0.0:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=trade_id,
                order_side=side,
                quantity=reduce_qty,
                reduce_only=True,
            ),
        )

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close
        prev_ema = self._prev_ema
        self._ema.update_raw(close)
        self._macd_fast.update_raw(close)
        self._macd_slow.update_raw(close)
        self._update_rsi(close)
        self._closes.append(close)
        self._high_hist.append(high)
        self._low_hist.append(low)
        self._detect_pivots()
        if not (
            self._ema.initialized
            and self._macd_fast.initialized
            and self._macd_slow.initialized
            and self._rsi_initialized
            and len(self._closes) == self._closes.maxlen
        ):
            bands = self._bb_bands()
            if bands:
                self._prev_upper, self._prev_lower = bands
            self._prev_close = close
            self._prev_ema = float(self._ema.value) if self._ema.initialized else None
            return None

        macd_line = float(self._macd_fast.value) - float(self._macd_slow.value)
        self._macd_signal.update_raw(macd_line)
        if not self._macd_signal.initialized:
            self._prev_close = close
            self._prev_ema = float(self._ema.value)
            return None

        ema_val = float(self._ema.value)
        signal_line = float(self._macd_signal.value)
        upper, lower = self._bb_bands() or (0.0, 0.0)
        prev_upper = self._prev_upper
        prev_lower = self._prev_lower
        rsi_div_bull = (
            len(self._price_lows) >= 5
            and len(self._rsi_lows) >= 5
            and self._price_lows[-1] < self._price_lows[0]
            and self._rsi_lows[-1] > self._rsi_lows[0]
        )
        rsi_div_bear = (
            len(self._price_highs) >= 5
            and len(self._rsi_highs) >= 5
            and self._price_highs[-1] > self._price_highs[0]
            and self._rsi_highs[-1] < self._rsi_highs[0]
        )
        near_low = (
            len(self._price_lows) >= 2
            and abs(low - self._price_lows[-2]) / self._price_lows[-2] < 0.01
        )
        near_high = (
            len(self._price_highs) >= 2
            and abs(high - self._price_highs[-2]) / self._price_highs[-2] < 0.01
        )
        htf_low = self.config.use_htf_confirmation and self._htf_pivot_low_count == 2
        htf_high = self.config.use_htf_confirmation and self._htf_pivot_high_count == 2
        htf_ok_long = not self.config.use_htf_confirmation or htf_low
        htf_ok_short = not self.config.use_htf_confirmation or htf_high

        long_sig = short_sig = False
        if trade and prev_close is not None and prev_ema is not None:
            ema_cross_up = prev_close <= prev_ema and close > ema_val
            ema_cross_down = prev_close >= prev_ema and close < ema_val
            long_cond = (
                ema_cross_up
                and self._rsi_val > 60.0
                and macd_line > signal_line
                and near_low
                and rsi_div_bull
                and htf_ok_long
            )
            short_cond = (
                ema_cross_down
                and self._rsi_val < 40.0
                and macd_line < signal_line
                and near_high
                and rsi_div_bear
                and htf_ok_short
            )
            cross_lower = (
                prev_lower is not None
                and prev_close >= prev_lower
                and close < lower
            )
            cross_upper = (
                prev_upper is not None
                and prev_close <= prev_upper
                and close > upper
            )
            long_bb = cross_lower and self._rsi_val < 30.0
            short_bb = cross_upper and self._rsi_val > 70.0
            long_sig = long_cond or long_bb
            short_sig = short_cond or short_bb

        self._prev_close = close
        self._prev_ema = ema_val
        self._prev_upper = upper
        self._prev_lower = lower
        if not trade:
            return False, False
        return long_sig, short_sig

    def _bb_bands(self) -> tuple[float, float] | None:
        if len(self._closes) < self._closes.maxlen:
            return None
        values = list(self._closes)
        basis = sum(values) / len(values)
        deviation = sqrt(sum((v - basis) ** 2 for v in values) / len(values))
        if deviation <= 1e-5:
            deviation = 1e-5
        mult = float(self.config.bb_mult)
        return basis + mult * deviation, basis - mult * deviation

    def _detect_pivots(self) -> None:
        if len(self._high_hist) < 5 or len(self._low_hist) < 5:
            return
        highs = list(self._high_hist)
        lows = list(self._low_hist)
        pivot_high = highs[2] if highs[2] == max(highs) else None
        pivot_low = lows[2] if lows[2] == min(lows) else None
        if pivot_high is not None:
            self._price_highs.append(pivot_high)
            self._rsi_highs.append(self._rsi_val)
            self._htf_pivot_high_count = min(self._htf_pivot_high_count + 1, 10)
        if pivot_low is not None:
            self._price_lows.append(pivot_low)
            self._rsi_lows.append(self._rsi_val)
            self._htf_pivot_low_count = min(self._htf_pivot_low_count + 1, 10)
        if pivot_high is None and pivot_low is None and self._bar_idx % 100 == 0:
            self._htf_pivot_low_count = 0
            self._htf_pivot_high_count = 0

    def _update_rsi(self, close: float) -> None:
        if self._rsi_prev is None:
            self._rsi_prev = close
            return
        change = close - self._rsi_prev
        self._rsi_prev = close
        gain = max(change, 0.0)
        loss = max(-change, 0.0)
        period = int(self.config.rsi_length)
        self._rsi_count += 1
        if self._rsi_count <= period:
            self._rsi_up += gain
            self._rsi_down += loss
            if self._rsi_count == period:
                self._rsi_up /= period
                self._rsi_down /= period
                self._rsi_initialized = True
                self._set_rsi()
            return
        self._rsi_up = (self._rsi_up * (period - 1) + gain) / period
        self._rsi_down = (self._rsi_down * (period - 1) + loss) / period
        self._rsi_initialized = True
        self._set_rsi()

    def _set_rsi(self) -> None:
        if self._rsi_down == 0.0:
            self._rsi_val = 100.0
        elif self._rsi_up == 0.0:
            self._rsi_val = 0.0
        else:
            rs = self._rsi_up / self._rsi_down
            self._rsi_val = 100.0 - 100.0 / (1.0 + rs)

    def _enter_fraction(self, side: OrderSide, price: float, units: float) -> None:
        quantity = self._qty(price, units)
        if quantity is None:
            return
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )

    def _qty(self, price: float, units: float = 1.0):
        """Size ``units`` x order_fraction with the Runtime snapshot (filled + reserved)."""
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
                strategy_size_multiplier=units,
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
                     "strategy_size_multiplier": units,
                     "current_equity": snapshot.current_equity,
                     "current_gross_exposure": snapshot.current_gross_exposure,
                     "reserved_open_order_exposure": snapshot.reserved_open_order_exposure,
                     "maximum_notional": decision.maximum_notional,
                     "quantity": float(quantity), "actual_notional": minimums.actual_notional},
        )
        return quantity

    def _reset_trade(self) -> None:
        self._long_entry = 0.0
        self._short_entry = 0.0
        self._long_dca = 0
        self._short_dca = 0
        self._vol_stop = 0.0
        self._tp1 = 0.0
        self._tp2 = 0.0
        self._tp1_hit = False
        self._tp2_hit = False

    def _has_pending(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.cache.orders_open(instrument_id=trade_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=trade_id, strategy_id=self.id)
        )

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._ema.reset()
        self._macd_fast.reset()
        self._macd_slow.reset()
        self._macd_signal.reset()
        self._closes.clear()
        self._high_hist.clear()
        self._low_hist.clear()
        self._price_highs.clear()
        self._price_lows.clear()
        self._rsi_highs.clear()
        self._rsi_lows.clear()
        self._rsi_up = 0.0
        self._rsi_down = 0.0
        self._rsi_prev = None
        self._rsi_count = 0
        self._rsi_val = 50.0
        self._rsi_initialized = False
        self._htf_pivot_low_count = 0
        self._htf_pivot_high_count = 0
        self._bar_idx = 0
        self._prev_close = None
        self._prev_ema = None
        self._prev_upper = None
        self._prev_lower = None
        self._reset_trade()
        self._exit_pending = False
        self._deferred_entry = None
