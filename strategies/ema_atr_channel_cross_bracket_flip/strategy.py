from __future__ import annotations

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
from nautilus_trader.indicators import ExponentialMovingAverage
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "ema-atr-channel-cross-bracket-flip"


class _WilderAtr:
    def __init__(self, length: int) -> None:
        self.length = length
        self.value: float | None = None
        self._prev_close: float | None = None
        self._pending: list[float] = []

    @property
    def initialized(self) -> bool:
        return self.value is not None

    def update(self, high: float, low: float, close: float) -> None:
        tr = high - low
        if self._prev_close is not None:
            tr = max(tr, abs(high - self._prev_close), abs(low - self._prev_close))
        self._prev_close = close
        if self.value is None:
            self._pending.append(tr)
            if len(self._pending) < self.length:
                return
            self.value = sum(self._pending) / self.length
            return
        self.value = ((self.length - 1) * self.value + tr) / self.length


def _crossed_over(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a <= prev_b and a > b


def _crossed_under(prev_a: float, prev_b: float, a: float, b: float) -> bool:
    return prev_a >= prev_b and a < b


class EmaAtrChannelCrossBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    fast_length: PositiveInt = 1
    slow_length: PositiveInt = 4
    atr_length: PositiveInt = 2
    atr_multiplier: PositiveFloat = 2.5
    stop_loss_pct: PositiveFloat = 1.0
    take_profit_pct: PositiveFloat = 5.0
    trailing_atr_mult: PositiveFloat = 2.0
    warmup_days: PositiveInt = 30
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class EmaAtrChannelCrossBracketFlip(Strategy):
    """EMA cross with ATR channel filter, percent bracket, and ATR trail stop.

    FMZ index 5731 (高级均线交叉趋势跟踪策略结合ATR动态止盈止损系统-Advanced-EMA-
    Crossover-Trend-Following-Strategy-with-ATR-Based-Dynamic-Stop-Management-System.md).
    Long on ``crossover(fastEMA, slowEMA) and close > slowEMA + mult*atr``; short on
    mirrored crossunder; ``strategy.exit`` uses 1% stop, 5% limit, ``trail_points=atr*2``.
    Source ``period: 2m`` (Binance unsupported) → ``1-HOUR-LAST-EXTERNAL``; lengths
    rescaled ×2/60 preserving 5:20:10 → 1:4:2 (bare ``round`` collapses 20 to 1).

    2026-08-21: Fix slow/atr remap to 4/2 so fast/slow/atr keep Pine ratio after 2m→1h.

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot. A
    reversal closes reduce-only first and opens the new side (arming its
    brackets) only once the strategy is flat with no working orders. The
    existing percent stop/target fixed at entry plus the ATR trail is kept as
    the loss exit; a hit cancels orders and latches reduce-only closes until
    actually flat, with no entry on that path.
    """

    def __init__(self, config: EmaAtrChannelCrossBracketFlipConfig) -> None:
        super().__init__(config)
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.001 <= config.stop_loss_pct < 100.0:
            raise ValueError("stop_loss_pct must be in [0.001, 100)")
        if not 0.0 < config.take_profit_pct < 100.0:
            raise ValueError("take_profit_pct must be in (0, 100)")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        if config.fast_length >= config.slow_length:
            raise ValueError("fast_length must be less than slow_length")
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._fast = ExponentialMovingAverage(int(config.fast_length))
        self._slow = ExponentialMovingAverage(int(config.slow_length))
        self._atr = _WilderAtr(int(config.atr_length))
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_offset = 0.0
        self._best_price = 0.0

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
        long_sig, short_sig = self._advance(bar, trade=True)
        # A reversal that could not open before the next bar is stale.
        self._pending_reversal = None
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)
        if not self._exit_pending and (is_long or is_short) and self._stop_price <= 0.0:
            # Restart without recorded brackets: rebuild the percent stop/target from the
            # actual average fill; the ATR trail restarts only with the next entry.
            average = self._average_fill()
            if average is None:
                self._exit_pending = True
            else:
                self._set_brackets(entry=average, long=is_long, trail=0.0)
        if self._exit_pending:
            self._run_exit_latch(is_long, is_short)
            return

        if is_long or is_short:
            self._refresh_trail(high=high, low=low, long=is_long)
            if self._bracket_hit(long=is_long, high=high, low=low):
                self._clear_brackets()
                self._run_exit_latch(is_long, is_short)
                return

        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            if is_short:
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._fast.update_raw(close)
        self._slow.update_raw(close)
        self._atr.update(high, low, close)
        long_sig = short_sig = False
        if (
            trade
            and self._fast.initialized
            and self._slow.initialized
            and self._atr.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._fast.value)
            slow_val = float(self._slow.value)
            atr = float(self._atr.value or 0.0)
            channel = atr * float(self.config.atr_multiplier)
            if _crossed_over(prev_fast, prev_slow, fast_val, slow_val) and close > slow_val + channel:
                long_sig = True
            elif _crossed_under(prev_fast, prev_slow, fast_val, slow_val) and close < slow_val - channel:
                short_sig = True
        if self._fast.initialized and self._slow.initialized:
            self._prev_fast = float(self._fast.value)
            self._prev_slow = float(self._slow.value)
        return long_sig, short_sig

    def _set_brackets(self, *, entry: float, long: bool, trail: float) -> None:
        stop_frac = float(self.config.stop_loss_pct) / 100.0
        take_frac = float(self.config.take_profit_pct) / 100.0
        self._trail_offset = trail
        if long:
            self._stop_price = entry * (1.0 - stop_frac)
            self._take_profit_price = entry * (1.0 + take_frac)
            self._best_price = entry
        else:
            self._stop_price = entry * (1.0 + stop_frac)
            self._take_profit_price = entry * (1.0 - take_frac)
            self._best_price = entry

    def _refresh_trail(self, *, high: float, low: float, long: bool) -> None:
        if self._trail_offset <= 0.0:
            return
        if long:
            self._best_price = max(self._best_price, high)
            trail_stop = self._best_price - self._trail_offset
            self._stop_price = max(self._stop_price, trail_stop)
        else:
            self._best_price = min(self._best_price, low) if self._best_price > 0.0 else low
            trail_stop = self._best_price + self._trail_offset
            self._stop_price = min(self._stop_price, trail_stop) if self._stop_price > 0.0 else trail_stop

    def _bracket_hit(self, *, long: bool, high: float, low: float) -> bool:
        if self._stop_price <= 0.0 or self._take_profit_price <= 0.0:
            return False
        if long:
            return low <= self._stop_price or high >= self._take_profit_price
        return high >= self._stop_price or low <= self._take_profit_price

    def _clear_brackets(self) -> None:
        self._stop_price = 0.0
        self._take_profit_price = 0.0
        self._trail_offset = 0.0
        self._best_price = 0.0

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._try_pending_reversal()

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

    def _average_fill(self) -> float | None:
        for position in self._open_positions():
            average = float(position.avg_px_open)
            if average > 0.0:
                return average
        return None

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
        self._enter(*pending)

    def _enter(self, side: OrderSide, price: float) -> None:
        qty = self._qty(price)
        if qty is not None:
            self.submit_order(
                self.order_factory.market(
                    instrument_id=self.config.instrument_id,
                    order_side=side,
                    quantity=qty,
                ),
            )
            trail = float(self._atr.value or 0.0) * float(self.config.trailing_atr_mult)
            self._set_brackets(entry=price, long=side == OrderSide.BUY, trail=trail)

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
        self._atr = _WilderAtr(int(self.config.atr_length))
        self._prev_fast = None
        self._prev_slow = None
        self._clear_brackets()
        self._pending_reversal = None
        self._exit_pending = False
