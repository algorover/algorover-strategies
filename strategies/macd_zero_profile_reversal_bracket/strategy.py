from __future__ import annotations

from collections import deque
from datetime import timedelta

from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import RelativeStrengthIndex, SimpleMovingAverage
from nautilus_trader.indicators import MovingAverageType
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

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

STRATEGY_SLUG = "macd-zero-profile-reversal-bracket"


class MacdZeroProfileReversalBracketConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 3
    slow_ma_period: PositiveInt = 10
    signal_ma_period: PositiveInt = 16
    rsi_period: PositiveInt = 14
    short_lookback: PositiveInt = 3
    take_profit_pct: PositiveFloat = 0.008
    stop_loss_pct: PositiveFloat = 0.0075
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdZeroProfileReversalBracket(Strategy):
    """MACD profile zero-cross reversal entries with bracket exits.

    FMZ index 4026 (Multi-Timeframe-MACD-Zero-crossing.md). Pine ``3 10.0 Oscillator Profile
    Flagging``: four long/short entry blocks with MACD/signal slopes, RSI slope, and volume
    bias. Absolute Pine TP/SL (0.8/0.75) mapped to percent-of-price brackets; absolute
    ``volume > 300000`` gate omitted for crypto bar volume scale. Source ``basePeriod: 1h`` →
    ``1-HOUR-LAST-EXTERNAL``.

    Managed runtime contract: openings go only through the shared capital-fraction
    decision with the Runtime exposure snapshot, only when flat with no pending
    orders. A reversal closes reduce-only first and opens the new side only after
    the old position is closed (``on_position_closed``). A bracket hit cancels open
    orders and closes reduce-only, latched until actually flat with nothing pending.
    After a restart the preset bracket (fractions of price) is rebuilt from the
    actual average fill (``avg_px_open``); a net position without a strategy
    position record is closed.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, deferred reversal,
    exit latch and restart bracket rebuild.
    """

    def __init__(self, config: MacdZeroProfileReversalBracketConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a price fraction: at least 0.001 and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.short_lookback)
        self._fast = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow = SimpleMovingAverage(int(config.slow_ma_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), MovingAverageType.WILDER)
        self._macd_history: deque[float] = deque(maxlen=int(config.signal_ma_period))
        self._buy_vols: deque[float] = deque(maxlen=lb + 2)
        self._sell_vols: deque[float] = deque(maxlen=lb + 2)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._prev_rsi: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side: OrderSide | None = None
        self._exit_pending = False
        self._deferred_entry: tuple[OrderSide, float] | None = None

    def on_start(self) -> None:
        self.instrument = self.cache.instrument(self.config.instrument_id)
        if self.instrument is None:
            self.log.error(f"Instrument unavailable: {self.config.instrument_id}")
            self.stop()
            return
        start = self.clock.utc_now() - timedelta(days=self.config.warmup_days)
        self.request_bars(self.signal_bar_type, start=start)
        self.subscribe_bars(self.signal_bar_type)

    def on_historical_data(self, data) -> None:
        if isinstance(data, Bar) and data.bar_type == self.signal_bar_type:
            self._advance(data, trade=False)

    def on_bar(self, bar: Bar) -> None:
        if bar.bar_type != self.signal_bar_type or self.instrument is None:
            return
        # A deferred reversal entry belongs to the bar that produced it only.
        self._deferred_entry = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        is_long = self.portfolio.is_net_long(self.config.instrument_id)
        is_short = self.portfolio.is_net_short(self.config.instrument_id)
        in_position = is_long or is_short
        exit_now = self._exit_pending or (
            in_position and self._exit_due(high, low, is_long=is_long)
        )
        if exit_now:
            self._clear_bracket()
            if self._latch_exit(in_position):
                self._advance(bar, trade=False)
                return
            is_long = is_short = False

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals
        close = bar.close.as_double()

        if short_sig and not is_short:
            self._open_or_defer(OrderSide.SELL, close, reverse=is_long)
        elif long_sig and not is_long:
            self._open_or_defer(OrderSide.BUY, close, reverse=is_short)

    def _open_or_defer(self, side: OrderSide, price: float, *, reverse: bool) -> None:
        if reverse:
            # Close the opposite position first; open only once actually flat.
            self._clear_bracket()
            self._deferred_entry = (side, price)
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return
        self._enter(side, price)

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

    def _avg_entry(self) -> float | None:
        positions = self.cache.positions_open(
            instrument_id=self.config.instrument_id, strategy_id=self.id,
        )
        if not positions:
            return None
        entry = float(positions[0].avg_px_open)
        return entry if entry > 0.0 else None

    def _exit_due(self, high: float, low: float, *, is_long: bool) -> bool:
        """Bracket check of the held side; fails closed without a strategy position record."""
        entry = self._avg_entry()
        if entry is None:
            # Net position without a strategy position record: exit rather than hold unprotected.
            return True
        side = OrderSide.BUY if is_long else OrderSide.SELL
        if self._bracket_side != side:
            # Restart (bracket state lost): rebuild the preset bracket from the actual fill.
            self._arm_bracket(entry, long=is_long)
        return self._bracket_hit(long=is_long, high=high, low=low)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        span = high - low
        vol = bar.volume.as_double()
        if span <= 0.0:
            buy_vol = sell_vol = 0.0
        else:
            buy_vol = vol * ((close - low) / span)
            sell_vol = vol * ((high - close) / span)

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._rsi.update_raw(close)

        if not self._fast.initialized or not self._slow.initialized:
            self._buy_vols.appendleft(buy_vol)
            self._sell_vols.appendleft(sell_vol)
            return None

        macd = float(self._fast.value) - float(self._slow.value)
        self._macd_history.append(macd)
        if len(self._macd_history) < self._macd_history.maxlen:
            self._buy_vols.appendleft(buy_vol)
            self._sell_vols.appendleft(sell_vol)
            self._prev_macd = macd
            return None

        signal = sum(self._macd_history) / len(self._macd_history)
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd
        self._prev_signal = signal

        rsi_val = float(self._rsi.value) * 100.0 if self._rsi.initialized else None
        prev_rsi = self._prev_rsi
        rsi_slope = None
        if rsi_val is not None and prev_rsi is not None:
            rsi_slope = rsi_val - prev_rsi
        if rsi_val is not None:
            self._prev_rsi = rsi_val

        self._buy_vols.appendleft(buy_vol)
        self._sell_vols.appendleft(sell_vol)

        lb = int(self.config.short_lookback)
        if prev_macd is None or prev_signal is None or rsi_slope is None:
            return None

        macd_slope = macd - prev_macd
        signal_slope = signal - prev_signal
        has_bull_inversion = signal_slope < 0.0 and macd_slope > 0.0
        vol_bias_bull = self._vol_bias_bull(lb)

        long_c1 = has_bull_inversion and rsi_slope > 1.5
        long_c2 = not vol_bias_bull and rsi_slope > 3.0 and signal_slope > 0.0
        short_p1 = rsi_slope < -11.25 and macd_slope < 0.0 and signal_slope < 0.0
        short_p2 = (
            abs(abs(macd) - abs(signal)) < 0.1
            and buy_vol > sell_vol
            and has_bull_inversion
        )

        if not trade:
            return None
        return long_c1 or long_c2, short_p1 or short_p2

    def _vol_bias_bull(self, lb: int) -> bool:
        if len(self._buy_vols) < lb + 2:
            return False
        buys = list(self._buy_vols)
        sells = list(self._sell_vols)
        b = sum(buys[1:lb + 1])
        s = sum(sells[1:lb + 1])
        return b > s

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _arm_bracket(self, entry: float, *, long: bool) -> None:
        stop = float(self.config.stop_loss_pct)
        take = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - stop)
            self._take_profit_price = entry * (1.0 + take)
        else:
            self._stop_price = entry * (1.0 + stop)
            self._take_profit_price = entry * (1.0 - take)
        self._bracket_side = OrderSide.BUY if long else OrderSide.SELL

    def _clear_bracket(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._bracket_side = None

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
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
        # Bracket levels anchor at the signal close of the submitted entry, as in the source.
        self._arm_bracket(price, long=side == OrderSide.BUY)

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
        self._fast.reset()
        self._slow.reset()
        self._rsi.reset()
        self._macd_history.clear()
        self._buy_vols.clear()
        self._sell_vols.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._prev_rsi = None
        self._clear_bracket()
        self._bracket_side = None
        self._exit_pending = False
        self._deferred_entry = None
