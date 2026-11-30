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
from nautilus_trader.indicators import AverageTrueRange, ExponentialMovingAverage, MovingAverageType
from nautilus_trader.indicators import RelativeStrengthIndex
from nautilus_trader.model.data import Bar, BarType
from nautilus_trader.model.enums import OrderSide
from nautilus_trader.model.identifiers import InstrumentId
from nautilus_trader.model.instruments import Instrument
from nautilus_trader.model.objects import Quantity
from nautilus_trader.trading.strategy import Strategy

STRATEGY_SLUG = "flex-atr-ema-rsi-bracket-flip"


class FlexAtrEmaRsiBracketFlipConfig(ManagedStrategyConfig, frozen=True, kw_only=True):
    instrument_id: InstrumentId
    bar_type: BarType
    ema_fast_period: PositiveInt = 14
    ema_slow_period: PositiveInt = 38
    rsi_period: PositiveInt = 14
    atr_period: PositiveInt = 14
    rsi_midline: PositiveFloat = 50.0
    atr_stop_multiplier: PositiveFloat = 3.0
    atr_profit_multiplier: PositiveFloat = 1.5
    enable_trailing_stop: bool = True
    atr_trail_multiplier: PositiveFloat = 1.0
    stop_loss_pct: PositiveFloat = 10.0
    warmup_days: PositiveInt = 90
    initial_capital: PositiveFloat = 100000.0
    leverage: PositiveFloat = 1.0
    order_fraction: PositiveFloat = 0.3
    max_equivalent_leverage: PositiveFloat = 10.0
    max_total_exposure_fraction: PositiveFloat = 0.36


class FlexAtrEmaRsiBracketFlip(Strategy):
    """EMA cross with RSI midline filter and ATR bracket or trailing exits.

    FMZ index 4044 (Dynamic-Multi-Timeframe-ATR-Crossover-Strategy-Optimizing-Trend-Following-and-Risk-Management-with-Flexible-Parameters.md).
    Executable Pine on ``period: 1h`` uses 60m parameter set: EMA14/38, RSI14, ATR14;
    long on ``crossover(fast,slow) and rsi>50``, short on ``crossunder and rsi<50``;
    optional ATR trailing stop with ``trail_offset=atr*trail_mult`` plus ATR profit target.
    Source TF 1h → ``1-HOUR`` (no remap).

    Managed runtime contract: one netting position. Openings are sized by the
    shared capital-fraction decision against the Runtime exposure snapshot
    (replacing the Pine 10% equity default). An ATR trailing/target exit or an
    opposite crossover closes reduce-only first; a crossover on that bar opens
    only once the strategy is flat with no working orders. The added
    ``stop_loss_pct`` loss exit is measured from the actual average fill on
    completed bars; a hit cancels orders and latches reduce-only closes until
    actually flat.
    """

    def __init__(self, config: FlexAtrEmaRsiBracketFlipConfig) -> None:
        super().__init__(config)
        if config.ema_fast_period >= config.ema_slow_period:
            raise ValueError("ema_fast_period must be less than ema_slow_period")
        if config.leverage < 1.0:
            raise ValueError("leverage must be >= 1")
        if config.order_fraction > 1.0 or config.max_total_exposure_fraction > 1.0:
            raise ValueError("order_fraction and max_total_exposure_fraction must be <= 1")
        if config.order_fraction > config.max_total_exposure_fraction:
            raise ValueError("order_fraction exceeds exposure envelope")
        if not 0.1 <= config.stop_loss_pct < 100:
            raise ValueError("stop_loss_pct must be at least 0.1 and below 100")
        self._pending_reversal: tuple[OrderSide, float] | None = None
        self._exit_pending = False
        self.instrument: Instrument | None = None
        self.signal_bar_type = config.bar_type
        self._ema_fast = ExponentialMovingAverage(int(config.ema_fast_period))
        self._ema_slow = ExponentialMovingAverage(int(config.ema_slow_period))
        self._rsi = RelativeStrengthIndex(int(config.rsi_period), ma_type=MovingAverageType.WILDER)
        self._atr = AverageTrueRange(int(config.atr_period), ma_type=MovingAverageType.WILDER)
        self._prev_fast: float | None = None
        self._prev_slow: float | None = None
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._extreme = 0.0
        self._last_high_low: tuple[float, float] | None = None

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
        if self.instrument is None or bar.bar_type != self.signal_bar_type:
            return
        # A flip that could not open before the next bar is stale.
        self._pending_reversal = None

        close = bar.close.as_double()
        high = bar.high.as_double()
        low = bar.low.as_double()
        self._last_high_low = (high, low)
        trade_id = self.config.instrument_id
        is_long = self.portfolio.is_net_long(trade_id)
        is_short = self.portfolio.is_net_short(trade_id)

        if not self._exit_pending and (is_long or is_short) and self._stop_hit(
            high, low, is_long=is_long,
        ):
            self._exit_pending = True
        if self._exit_pending:
            self._clear_bracket()
            self._advance(bar, trade=False)
            self._run_exit_latch(is_long, is_short)
            return

        bracket_exit = False
        if (is_long or is_short) and self._atr.initialized:
            atr = float(self._atr.value)
            if is_long:
                self._extreme = max(self._extreme, high)
                if self.config.enable_trailing_stop:
                    candidate = self._extreme - atr * float(self.config.atr_trail_multiplier)
                    self._trail_stop = (
                        candidate if self._trail_stop <= 0.0 else max(self._trail_stop, candidate)
                    )
                else:
                    self._trail_stop = close - atr * float(self.config.atr_stop_multiplier)
                self._take_profit = close + atr * float(self.config.atr_profit_multiplier)
                bracket_exit = close <= self._trail_stop or close >= self._take_profit
            else:
                self._extreme = min(self._extreme, low) if self._extreme > 0.0 else low
                if self.config.enable_trailing_stop:
                    candidate = self._extreme + atr * float(self.config.atr_trail_multiplier)
                    self._trail_stop = (
                        candidate if self._trail_stop <= 0.0 else min(self._trail_stop, candidate)
                    )
                else:
                    self._trail_stop = close + atr * float(self.config.atr_stop_multiplier)
                self._take_profit = close - atr * float(self.config.atr_profit_multiplier)
                bracket_exit = close >= self._trail_stop or close <= self._take_profit

        long_sig, short_sig = self._advance(bar, trade=True)
        if bracket_exit:
            # Close reduce-only first; a crossover on this bar opens only once flat.
            self._clear_bracket()
            if long_sig:
                self._pending_reversal = (OrderSide.BUY, close)
            elif short_sig:
                self._pending_reversal = (OrderSide.SELL, close)
            self.close_all_positions(trade_id, reduce_only=True)
            return
        if self._has_pending() or (not long_sig and not short_sig):
            return

        if long_sig and not is_long:
            if is_short:
                self._clear_bracket()
                self._reverse(OrderSide.BUY, close)
            else:
                self._enter(OrderSide.BUY, close)
        elif short_sig and not is_short:
            if is_long:
                self._clear_bracket()
                self._reverse(OrderSide.SELL, close)
            else:
                self._enter(OrderSide.SELL, close)

    def _advance(self, bar: Bar, *, trade: bool) -> tuple[bool, bool]:
        close = bar.close.as_double()
        prev_fast = self._prev_fast
        prev_slow = self._prev_slow
        self._ema_fast.update_raw(close)
        self._ema_slow.update_raw(close)
        self._rsi.update_raw(close)
        self._atr.update_raw(bar.high.as_double(), bar.low.as_double(), close)

        long_sig = short_sig = False
        if (
            trade
            and self._ema_fast.initialized
            and self._ema_slow.initialized
            and self._rsi.initialized
            and prev_fast is not None
            and prev_slow is not None
        ):
            fast_val = float(self._ema_fast.value)
            slow_val = float(self._ema_slow.value)
            rsi_val = float(self._rsi.value)
            mid = float(self.config.rsi_midline)
            long_sig = prev_fast <= prev_slow and fast_val > slow_val and rsi_val > mid
            short_sig = prev_fast >= prev_slow and fast_val < slow_val and rsi_val < mid

        if self._ema_fast.initialized and self._ema_slow.initialized:
            self._prev_fast = float(self._ema_fast.value)
            self._prev_slow = float(self._ema_slow.value)
        return long_sig, short_sig

    def _arm_bracket(self, close: float, high: float, low: float, *, is_long: bool) -> None:
        if not self._atr.initialized:
            return
        atr = float(self._atr.value)
        if is_long:
            self._extreme = high
            if self.config.enable_trailing_stop:
                self._trail_stop = self._extreme - atr * float(self.config.atr_trail_multiplier)
            else:
                self._trail_stop = close - atr * float(self.config.atr_stop_multiplier)
            self._take_profit = close + atr * float(self.config.atr_profit_multiplier)
        else:
            self._extreme = low
            if self.config.enable_trailing_stop:
                self._trail_stop = self._extreme + atr * float(self.config.atr_trail_multiplier)
            else:
                self._trail_stop = close + atr * float(self.config.atr_stop_multiplier)
            self._take_profit = close - atr * float(self.config.atr_profit_multiplier)

    def _clear_bracket(self) -> None:
        self._trail_stop = 0.0
        self._take_profit = 0.0
        self._extreme = 0.0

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
        high, low = self._last_high_low or (price, price)
        self._arm_bracket(price, high, low, is_long=side == OrderSide.BUY)

    def _stop_hit(self, high: float, low: float, *, is_long: bool) -> bool:
        """Percent stop from the actual average fill; a missing fill price latches an exit."""
        entry = self._average_fill()
        if entry is None:
            return True
        pct = float(self.config.stop_loss_pct)
        if is_long:
            return low * 100.0 <= entry * (100.0 - pct)
        return high * 100.0 >= entry * (100.0 + pct)

    def on_position_closed(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def on_order_canceled(self, event) -> None:
        self._release_exit_latch_if_flat()
        self._try_pending_reversal()

    def _has_pending(self) -> bool:
        return bool(
            self.cache.orders_open(instrument_id=self.config.instrument_id, strategy_id=self.id)
            or self.cache.orders_inflight(instrument_id=self.config.instrument_id, strategy_id=self.id)
        )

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
        self._ema_fast.reset()
        self._ema_slow.reset()
        self._rsi.reset()
        self._atr.reset()
        self._prev_fast = None
        self._prev_slow = None
        self._clear_bracket()
        self._last_high_low = None
        self._pending_reversal = None
        self._exit_pending = False
