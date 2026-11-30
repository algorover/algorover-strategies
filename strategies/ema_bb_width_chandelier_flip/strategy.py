from __future__ import annotations

from collections import deque
from datetime import timedelta
from math import sqrt

from algorover_backtest_core.exposure_gate import account_exposure_snapshot
from algorover_backtest_core.managed_config import ManagedStrategyConfig
from algorover_backtest_core.order_sizing import (
    OrderSizingError, capital_fraction_decision, round_order_quantity, validate_order_minimums,
)
from algorover_backtest_core.runtime_events import emit_order_sizing_approved, emit_order_sizing_rejection
from nautilus_trader.config import PositiveFloat, PositiveInt
from nautilus_trader.indicators import AverageTrueRange
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.trading.strategy import Strategy


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


STRATEGY_SLUG = "ema-bb-width-chandelier-flip"


class EmaBbWidthChandelierFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    slow_ma_length: PositiveInt = 50
    fast_ma_length: PositiveInt = 20
    bb_length: PositiveInt = 40
    bb_mult: PositiveFloat = 2.0
    width_roc_threshold: PositiveFloat = 9.0
    chandelier_length: PositiveInt = 22
    chandelier_mult: PositiveFloat = 4.0
    allow_long: bool = True
    allow_short: bool = True
    stop_loss_pct: PositiveFloat = 15.0
    warmup_days: PositiveInt = 120
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaBbWidthChandelierFlip(Strategy):
    """EMA trend plus BB width expansion entries with chandelier exits.

    FMZ index 5648 (震荡反转均线系统策略EMA-Oscillation-Reversal-System-Strategy.md).
    Long when fast EMA above slow EMA and BB-width ROC crosses above threshold;
    short when fast below slow with the same expansion signal. Exit long on
    ``crossunder(close, chandelier_long)``; exit short on ``crossover(close,
    chandelier_short)``. Source ``period: 1d`` → ``1-DAY-LAST-EXTERNAL``.

    Opening orders go only through the shared managed capital-fraction decision
    with the Runtime exposure snapshot. Chandelier exits and opposite entries close
    reduce-only first; any entry on that bar opens in ``on_position_closed`` only
    when flat with no pending orders. A ``stop_loss_pct`` stop from the actual
    average fill (``avg_px_open``, so it survives restarts) is checked on completed
    bars; a breach cancels open orders and closes reduce-only, latching until flat
    with nothing pending.

    Changelog 2026-09-26: Strategy Refactor V3 managed sizing, close-then-open flip,
    avg-fill percent stop and exit latch.
    """

    def __init__(self, config: EmaBbWidthChandelierFlipConfig) -> None:
        super().__init__(config)
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if config.max_total_exposure_fraction > 1.0:
            raise ValueError("max_total_exposure_fraction must be <= 1")
        if not 0.01 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.01 and below 100")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._slow = ExponentialMovingAverage(int(config.slow_ma_length))
        self._fast = ExponentialMovingAverage(int(config.fast_ma_length))
        bb_len = int(config.bb_length)
        self._closes: deque[float] = deque(maxlen=bb_len)
        self._prev_width: float | None = None
        self._prev_roc: float | None = None
        self._prev_close: float | None = None
        self._highs: deque[float] = deque(maxlen=int(config.chandelier_length))
        self._lows: deque[float] = deque(maxlen=int(config.chandelier_length))
        self._atr = AverageTrueRange(int(config.chandelier_length))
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
        close = bar.close.as_double()
        signals = self._advance(bar, trade=True)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        in_position = is_long or is_short
        # A deferred entry belongs to the bar that produced it only.
        self._deferred_entry = None
        stop_hit = in_position and self._stop_hit(
            bar.high.as_double(), bar.low.as_double(), is_long=is_long,
        )
        if self._exit_pending or stop_hit:
            if self._latch_exit(in_position):
                return
            is_long = is_short = in_position = False
        if signals is None or self._has_pending():
            return
        long_entry, short_entry, long_exit, short_exit = signals
        exit_now = (long_exit and is_long) or (short_exit and is_short)
        holding_long = is_long and not exit_now
        holding_short = is_short and not exit_now

        side = None
        if long_entry and self.config.allow_long and not holding_long:
            side = OrderSide.BUY
        elif short_entry and self.config.allow_short and not holding_short:
            side = OrderSide.SELL
        if in_position and (exit_now or side is not None):
            # Close first; any entry opens only once actually flat.
            if side is not None:
                self._deferred_entry = (side, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if side is not None:
            self._enter(side, close)

    def on_position_closed(self, event) -> None:
        if event.instrument_id != self.config.instrument_id or self._deferred_entry is None:
            return
        side, price = self._deferred_entry
        self._deferred_entry = None
        if self._exit_pending or not self._is_flat() or self._has_pending():
            return
        self._enter(side, price)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; no strategy memory needed after restart."""
        positions = self.cache.positions_open(instrument_id=self.config.instrument_id)
        if not positions:
            return False
        avg = float(positions[0].avg_px_open)
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= avg * (100.0 - pct)
        return high * 100.0 >= avg * (100.0 + pct)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool, bool, bool] | None:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_close = self._prev_close

        self._slow.update_raw(close)
        self._fast.update_raw(close)
        self._highs.append(high)
        self._lows.append(low)
        self._atr.update_raw(high, low, close)
        self._closes.append(close)
        bb_len = int(self.config.bb_length)
        if not self._slow.initialized or not self._fast.initialized:
            self._prev_close = close
            return None
        if len(self._closes) < bb_len:
            self._prev_close = close
            return None
        if not self._atr.initialized:
            self._prev_close = close
            return None
        if len(self._highs) < int(self.config.chandelier_length):
            self._prev_close = close
            return None

        window = list(self._closes)
        mean = sum(window) / bb_len
        if mean == 0.0:
            self._prev_close = close
            return None
        stdev = sqrt(sum((x - mean) ** 2 for x in window) / bb_len)
        upper = mean + stdev * float(self.config.bb_mult)
        lower = mean - stdev * float(self.config.bb_mult)
        width = (upper - lower) / mean
        prev_width = self._prev_width
        roc = None
        if prev_width is not None and prev_width != 0.0:
            roc = (width - prev_width) / prev_width * 100.0
        self._prev_width = width

        slow = float(self._slow.value)
        fast = float(self._fast.value)
        atr = float(self._atr.value)
        ch_long = max(self._highs) - atr * float(self.config.chandelier_mult)
        ch_short = min(self._lows) + atr * float(self.config.chandelier_mult)

        long_entry = short_entry = long_exit = short_exit = False
        prev_roc = self._prev_roc
        if trade and roc is not None and prev_roc is not None:
            width_cross = _crossed_over(prev_roc, float(self.config.width_roc_threshold), roc, float(self.config.width_roc_threshold))
            long_entry = fast > slow and width_cross and self.config.allow_long
            short_entry = fast < slow and width_cross and self.config.allow_short
        if trade and prev_close is not None:
            long_exit = _crossed_under(prev_close, ch_long, close, ch_long)
            short_exit = _crossed_over(prev_close, ch_short, close, ch_short)

        self._prev_roc = roc
        self._prev_close = close
        if not trade or roc is None:
            return None
        return long_entry, short_entry, long_exit, short_exit

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(
                instrument_id=self.config.instrument_id,
                strategy_id=self.id,
            )
        )

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is None:
            return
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

    def _latch_exit(self, in_position: bool) -> bool:
        """Cancel open orders and keep closing reduce-only until flat with nothing pending."""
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
        self._slow.reset()
        self._fast.reset()
        self._closes.clear()
        self._prev_width = None
        self._prev_roc = None
        self._prev_close = None
        self._highs.clear()
        self._lows.clear()
        self._atr.reset()
        self._exit_pending = False
        self._deferred_entry = None
