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
from nautilus_trader.indicators import SimpleMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "macd-vol-profile-reversal"


class MacdVolProfileReversalConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_ma_period: PositiveInt = 3
    slow_ma_period: PositiveInt = 10
    signal_ma_period: PositiveInt = 16
    signal_bias: PositiveFloat = 0.26
    macd_bias: PositiveFloat = 0.8
    short_lookback: PositiveInt = 3
    take_profit_pct: PositiveFloat = 0.0075
    stop_loss_pct: PositiveFloat = 0.005
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class MacdVolProfileReversal(Strategy):
    """SMA MACD profile reversal with volume bias filters.

    FMZ index 3151 (Dual-Moving-Average-Reversal-Tracking-Strategy.md). Pine
    ``3 10 Oscillator Profile Flagging``: SMA(3)-SMA(10) MACD with signal SMA(16),
    buy/sell volume slopes, and inversion patterns for counter-trend entries.
    Pine absolute TP/SL (0.75/0.5) converted to percent-of-price brackets.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    Review 2026-08-13: price rising/falling counts start at ``close[1]`` like Pine
    ``getPriceRising/Falling``, not the current bar.

    Managed runtime contract (Strategy Refactor V3): openings go only through the shared
    capital-fraction decision with the Runtime exposure snapshot. A flip closes the
    opposite position reduce-only first and opens only once flat with nothing pending.
    A bracket exit latches (cancel open orders, keep closing reduce-only) until flat with
    nothing pending; no entry on that path. After a restart an open position without
    bracket state rebuilds both levels from the actual average entry price; a net
    position without a strategy position record is closed through the latch.
    """

    def __init__(self, config: MacdVolProfileReversalConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 1.0:
            raise ValueError("stop_loss_pct is a price fraction: at least 0.001 and below 1")
        if not 0.0 < config.take_profit_pct < 1.0:
            raise ValueError("take_profit_pct is a price fraction: positive and below 1")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        lb = int(config.short_lookback)
        self._fast = SimpleMovingAverage(int(config.fast_ma_period))
        self._slow = SimpleMovingAverage(int(config.slow_ma_period))
        self._macd_history: deque[float] = deque(maxlen=int(config.signal_ma_period))
        self._closes: deque[float] = deque(maxlen=lb + 2)
        self._buy_vols: deque[float] = deque(maxlen=lb + 2)
        self._sell_vols: deque[float] = deque(maxlen=lb + 2)
        self._prev_macd: float | None = None
        self._prev_signal: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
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

        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        # A flip that could not open before the next bar is stale; the new bar decides.
        self._deferred_entry = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        if self._exit_pending or (in_position and not self._open_positions()):
            if self._latch_exit(in_position):
                # Keep indicators current while the exit latch is active; no entry on this path.
                self._advance(bar, trade=False)
                return
            is_long = is_short = False
        if (is_long or is_short) and self._stop_price <= 0.0:
            self._rebuild_brackets(long=is_long)
        if (is_long or is_short) and self._bracket_hit(long=is_long, high=high, low=low):
            self._latch_exit(True)
            self._advance(bar, trade=False)
            return

        signals = self._advance(bar, trade=True)
        if signals is None or self._has_pending():
            return
        long_sig, short_sig = signals

        if short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)
        elif long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        span = high - low
        if span <= 0.0:
            buy_vol = sell_vol = 0.0
        else:
            buy_vol = bar.volume.as_double() * ((close - low) / span)
            sell_vol = bar.volume.as_double() * ((high - close) / span)

        self._fast.update_raw(close)
        self._slow.update_raw(close)
        if not self._fast.initialized or not self._slow.initialized:
            self._closes.appendleft(close)
            self._buy_vols.appendleft(buy_vol)
            self._sell_vols.appendleft(sell_vol)
            return None

        macd = float(self._fast.value) - float(self._slow.value)
        self._macd_history.append(macd)
        if len(self._macd_history) < self._macd_history.maxlen:
            self._closes.appendleft(close)
            self._buy_vols.appendleft(buy_vol)
            self._sell_vols.appendleft(sell_vol)
            self._prev_macd = macd
            return None

        signal = sum(self._macd_history) / len(self._macd_history)
        prev_macd = self._prev_macd
        prev_signal = self._prev_signal
        self._prev_macd = macd
        self._prev_signal = signal

        self._closes.appendleft(close)
        self._buy_vols.appendleft(buy_vol)
        self._sell_vols.appendleft(sell_vol)

        lb = int(self.config.short_lookback)
        if len(self._closes) < lb + 2 or prev_macd is None or prev_signal is None:
            return None

        macd_slope = macd - prev_macd
        signal_slope = signal - prev_signal

        has_bull_inversion = signal_slope < 0.0 and macd_slope > 0.0
        has_positive_macd_bias = macd > float(self.config.macd_bias)
        has_signal_seller_bias = abs(signal) >= float(self.config.signal_bias) and signal < 0.0
        buyer_vol_bias = buy_vol > sell_vol * 1.5

        price_rising = self._count_rising(self._closes, lb) == lb
        buyer_vol_count = self._count_buyer_bias(lb)
        price_falling = self._count_falling(self._closes, lb) == lb
        vol_bias_bull = self._vol_bias_bull(lb)

        short_sig = (
            trade
            and buyer_vol_bias
            and price_rising
            and buyer_vol_count == lb
            and has_positive_macd_bias
            and has_bull_inversion
        )
        long_sig = (
            trade
            and price_falling
            and not vol_bias_bull
            and signal_slope < 0.0
            and has_signal_seller_bias
        )
        return long_sig, short_sig

    def _count_rising(self, closes: deque[float], lb: int) -> int:
        items = list(closes)
        count = 0
        for i in range(1, lb + 1):
            if items[i] > items[i + 1]:
                count += 1
        return count

    def _count_falling(self, closes: deque[float], lb: int) -> int:
        items = list(closes)
        count = 0
        for i in range(1, lb + 1):
            if items[i] < items[i + 1]:
                count += 1
        return count

    def _count_buyer_bias(self, lb: int) -> int:
        buys = list(self._buy_vols)
        sells = list(self._sell_vols)
        count = 0
        for i in range(1, lb + 1):
            if buys[i] > sells[i]:
                count += 1
        return count

    def _vol_bias_bull(self, lb: int) -> bool:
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

    def _set_brackets(self, *, long: bool, entry: float) -> None:
        """Fraction-of-price brackets around ``entry`` (source: signal close)."""
        sl = float(self.config.stop_loss_pct)
        tp = float(self.config.take_profit_pct)
        if long:
            self._stop_price = entry * (1.0 - sl)
            self._take_profit_price = entry * (1.0 + tp)
        else:
            self._stop_price = entry * (1.0 + sl)
            self._take_profit_price = entry * (1.0 - tp)

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    def _rebuild_brackets(self, *, long: bool) -> None:
        """Restart recovery: rebuild both bracket levels from the actual average entry price."""
        positions = self._open_positions()
        entry = float(positions[0].avg_px_open) if positions else 0.0
        if entry > 0.0:
            self._set_brackets(long=long, entry=entry)

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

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
            # Source brackets anchor to the signal close of the entry bar.
            self._set_brackets(long=side == OrderSide.BUY, entry=price)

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

    def on_position_closed(self, event) -> None:
        self._clear_brackets()
        self._try_deferred_entry()

    def on_order_canceled(self, event) -> None:
        self._try_deferred_entry()

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only once flat with nothing pending."""
        self._deferred_entry = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_deferred_entry(self) -> None:
        deferred = self._deferred_entry
        if deferred is None or self._exit_pending:
            return
        if self._is_in_position() or self._has_pending():
            return
        self._deferred_entry = None
        side, price = deferred
        self._enter(side, price)

    def _is_in_position(self) -> bool:
        trade_id = self.config.instrument_id
        return bool(
            self.portfolio.is_net_long(trade_id)
            or self.portfolio.is_net_short(trade_id)
            or self.cache.positions_open(instrument_id=trade_id, strategy_id=self.id)
        )

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing until actually flat with nothing pending.

        Returns True while the exit is still in progress; no entry is taken on this path.
        """
        self._exit_pending = True
        self._deferred_entry = None
        self._clear_brackets()
        self.cancel_all_orders(self.config.instrument_id)
        if in_position:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
            return True
        if self._has_pending():
            return True
        self._exit_pending = False
        return False

    def on_stop(self) -> None:
        self._deferred_entry = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._macd_history.clear()
        self._closes.clear()
        self._buy_vols.clear()
        self._sell_vols.clear()
        self._prev_macd = None
        self._prev_signal = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._exit_pending = False
        self._deferred_entry = None
