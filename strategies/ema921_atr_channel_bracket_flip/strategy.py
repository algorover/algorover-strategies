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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema921-atr-channel-bracket-flip"


class Ema921AtrChannelBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 9
    slow_length: PositiveInt = 21
    channel_length: PositiveInt = 2
    atr_length: PositiveInt = 2
    atr_multiplier: PositiveFloat = 2.0
    stop_loss_pct: PositiveFloat = 10.0
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.37
    warmup_days: PositiveInt = 30


class Ema921AtrChannelBracketFlip(Strategy):
    """EMA 9/21 cross with close filter and rolling ATR channel brackets.

    FMZ index 5799 (黄金快速突破EMA交易策略Gold-Fast-Breakthrough-EMA-Trading-Strategy.md).
    Long on ``crossover(fast, slow)`` with ``close > slow``; short on crossunder with
    ``close < slow``. ``strategy.exit`` stop/limit at ``lowest/highest(channel_length)
    ± ATR*multiplier`` refreshed every bar. Unused ``profitTarget`` input omitted.
    Source ``period: 1h`` → ``1-HOUR-LAST-EXTERNAL``.
    2026-08-21 review: fix rolling low/high window double-counting current bar.

    Managed runtime contract: one netting position sized by the shared
    capital-fraction decision against the Runtime exposure snapshot. A reversal
    closes reduce-only first and opens only once flat with no working orders.
    The channel levels include the current bar's low/high, so they effectively
    never trigger on the completed bar that refreshes them; the migration adds a percent stop (``stop_loss_pct``) from the
    actual average fill. Any stop/limit hit cancels orders and latches reduce-only
    closes until actually flat.
    """

    def __init__(self, config: Ema921AtrChannelBracketFlipConfig) -> None:
        super().__init__(config)
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.01 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.01, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._atr = AverageTrueRange(int(config.atr_length))
        self._lows: deque[float] = deque(maxlen=int(config.channel_length))
        self._highs: deque[float] = deque(maxlen=int(config.channel_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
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

        long_entry, short_entry, long_stop, long_tp, short_stop, short_tp = self._advance(
            bar,
            trade=True,
        )
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        high = bar.high.as_double()
        low = bar.low.as_double()
        close = bar.close.as_double()
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        bracket_hit = False
        if is_long:
            self._stop_price = long_stop
            self._take_profit_price = long_tp
            bracket_hit = self._bracket_hit(long=True, high=high, low=low)
        elif is_short:
            self._stop_price = short_stop
            self._take_profit_price = short_tp
            bracket_hit = self._bracket_hit(long=False, high=high, low=low)
        if self._exit_pending or bracket_hit or self._stop_breached(bar):
            self._clear_brackets()
            self._run_exit_latch(is_long, is_short)
            return

        if self._has_pending():
            return

        if long_entry and not is_long:
            self._stage(OrderSide.BUY, close, is_short)
        elif short_entry and not is_short:
            self._stage(OrderSide.SELL, close, is_long)

    def _stage(self, side: OrderSide, price: float, opposite_open: bool) -> None:
        if opposite_open:
            self._reverse(side, price)
        else:
            self._open(side, price)

    def _open(self, side: OrderSide, price: float) -> None:
        self._enter(side, price)

    def _advance(
        self,
        bar: Bar,
        *,
        trade: bool,
    ) -> tuple[bool, bool, float, float, float, float]:
        close = bar.close.as_double()
        low = bar.low.as_double()
        high = bar.high.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.handle_bar(bar)

        long_entry = short_entry = False
        long_stop = long_tp = short_stop = short_tp = 0.0
        channel_len = int(self.config.channel_length)
        lows_window = list(self._lows) + [low]
        highs_window = list(self._highs) + [high]
        ready = (
            self._fast.initialized
            and self._slow.initialized
            and self._atr.initialized
            and len(lows_window) >= channel_len
            and len(highs_window) >= channel_len
        )
        if ready:
            atr = float(self._atr.value)
            mult = float(self.config.atr_multiplier)
            roll_low = min(lows_window[-channel_len:])
            roll_high = max(highs_window[-channel_len:])
            long_stop = roll_low - atr * mult
            long_tp = roll_high + atr * mult
            short_stop = roll_high + atr * mult
            short_tp = roll_low - atr * mult
            if trade:
                fast_val = float(self._fast.value)
                slow_val = float(self._slow.value)
                if prev_fast is not None and prev_slow is not None:
                    long_entry = prev_fast <= prev_slow and fast_val > slow_val and close > slow_val
                    short_entry = prev_fast >= prev_slow and fast_val < slow_val and close < slow_val
                self._prev_fast = fast_val
                self._prev_slow = slow_val
        elif self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)

        self._lows.append(low)
        self._highs.append(high)
        return long_entry, short_entry, long_stop, long_tp, short_stop, short_tp

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price == 0.0 and self._take_profit_price == 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0

    # ------------------------------------------------------------ order state

    def _open_orders(self) -> list:
        instrument_id = self.config.instrument_id
        return list(self.cache.orders_inflight(instrument_id=instrument_id, strategy_id=self.id)) + list(
            self.cache.orders_open(instrument_id=instrument_id, strategy_id=self.id)
        )

    def _has_pending(self) -> bool:
        return bool(self._open_orders())

    def _open_positions(self) -> list:
        return list(
            self.cache.positions_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

    # ------------------------------------------------------------ risk exits

    def _stop_breached(self, bar: Bar) -> bool:
        """Percent stop from the actual average fill, compared scaled by 100."""
        pct = float(self.config.stop_loss_pct)
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average <= 0.0:
                continue
            if position.is_long and bar.low.as_double() * 100.0 <= average * (100.0 - pct):
                return True
            if position.is_short and bar.high.as_double() * 100.0 >= average * (100.0 + pct):
                return True
        return False

    def _run_exit_latch(self, is_long: bool, is_short: bool) -> None:
        """Cancel orders and close reduce-only until actually flat with no orders."""
        self._exit_pending = True
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        if is_long or is_short:
            self.close_all_positions(self.config.instrument_id, reduce_only=True)
        elif not self._has_pending():
            self._exit_pending = False

    def _release_exit_latch_if_flat(self) -> None:
        if self._exit_pending and not self._open_positions() and not self._has_pending():
            self._exit_pending = False

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

    # --------------------------------------------------------------- openings

    def _reverse(self, side: OrderSide, price: float) -> None:
        """Close the opposite position reduce-only; open only after flat with no orders."""
        self._pending_reversal = (side, price)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)

    def _try_pending_reversal(self) -> None:
        pending = self._pending_reversal
        if pending is None or self._exit_pending:
            return
        if self._open_positions() or self._has_pending():
            return
        self._pending_reversal = None
        self._open(*pending)

    def _enter(self, side: OrderSide, price: float) -> bool:
        quantity = self._qty(price)
        if quantity is None:
            return False
        self.submit_order(
            self.order_factory.market(
                instrument_id=self.config.instrument_id,
                order_side=side,
                quantity=quantity,
            ),
        )
        return True

    def _qty(self, price: float) -> Quantity | None:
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
        self._pending_reversal = None
        self.cancel_all_orders(self.config.instrument_id)
        self.close_all_positions(self.config.instrument_id, reduce_only=True)
        self.unsubscribe_bars(self.signal_bar_type)

    def on_reset(self) -> None:
        self._fast.reset()
        self._slow.reset()
        self._atr.reset()
        self._lows.clear()
        self._highs.clear()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
